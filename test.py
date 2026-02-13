import threading
import time
from http import server
from socketserver import ThreadingMixIn

import cv2
from networktables import NetworkTables
from ultralytics import YOLO

# --- CONFIGURATION ---
ROBOT_IP = "10.4.88.2"
TABLE_NAME = "Vision"
MODEL_PATH = "./host_scripts/best.onnx"
STREAM_PORT = 5000
IN_COMP = False

# Global buffer for the web stream
output_frame = None
lock = threading.Lock()

# 1. Initialize NetworkTables
NetworkTables.initialize(server=ROBOT_IP)
sd = NetworkTables.getTable(TABLE_NAME)

# 2. Load Model
model = YOLO(MODEL_PATH)

# 3. Camera Setup - Using 0 because of the Docker mapping /dev/video1:/dev/video0
cap = cv2.VideoCapture(0)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# --- WEB SERVER COMPONENTS ---


class CamHandler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith(".mjpg"):
            self.send_response(200)
            self.send_header(
                "Content-type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.end_headers()
            try:
                while True:
                    with lock:
                        if output_frame is None:
                            continue
                        # Lower JPEG quality to 50% to stay under FRC bandwidth limits
                        _, buffer = cv2.imencode(
                            ".jpg", output_frame, [cv2.IMWRITE_JPEG_QUALITY, 50]
                        )

                    self.wfile.write(b"--frame\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(buffer)))
                    self.end_headers()
                    self.wfile.write(buffer.tobytes())
                    self.wfile.write(b"\r\n")
                    time.sleep(0.04)  # ~25 FPS
            except Exception:
                pass
        else:
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<html><body style='margin:0; background:#333;'><img src='/stream.mjpg' style='width:100%;'></body></html>"
            )


class ThreadedHTTPServer(ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True


def start_web_server():
    if not IN_COMP:
        server_address = ("", STREAM_PORT)
        httpd = ThreadedHTTPServer(server_address, CamHandler)
        print(f"✅ Stream Online at http://{ROBOT_IP}:{STREAM_PORT}/stream.mjpg")
        httpd.serve_forever()


# --- MAIN PROCESSING LOOP ---

if __name__ == "__main__":
    # Start the web server in a background thread
    web_thread = threading.Thread(target=start_web_server, daemon=True)
    web_thread.start()

    print(f"🚀 Vision Started: {frame_width}x{frame_height}")

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("⚠️ Camera read failed")
                break

            # Run Inference
            results = model.predict(frame, conf=0.5, verbose=False)

            names = []
            box_data = []

            # Process Detections
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    label = model.names[cls]
                    names.append(label)

                    # Get center-based coordinates (xywh)
                    x, y, w, h = box.xywh[0].tolist()

                    # Normalization (-1.0 to 1.0)
                    norm_x = (x - (frame_width / 2)) / (frame_width / 2)
                    norm_y = (y - (frame_height / 2)) / (frame_height / 2)
                    norm_w = w / frame_width
                    norm_h = h / frame_height

                    box_data.extend([norm_x, norm_y, norm_w, norm_h])

            # Update NetworkTables
            sd.putStringArray("Labels", names)
            sd.putNumberArray("Boxes", box_data)
            sd.putNumber("LastUpdate", time.time())

            # Annotate and update the global buffer for the web stream
            if not IN_COMP:
                annotated_frame = results[0].plot()
                with lock:
                    output_frame = annotated_frame
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        cap.release()
        # cv2.destroyAllWindows() removed to prevent Docker crash
        print("Cleaned up resources")
