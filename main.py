import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
from networktables import NetworkTables
from ultralytics import YOLO

# --- CONFIGURATION ---
ROBOT_IP = "127.0.0.1"
TABLE_NAME = "Vision"
MODEL_PATH = "best.pt"
HTTP_PORT = 5000

# Global storage for the latest frame
latest_frame = None
frame_lock = threading.Lock()

# 1. Initialize NetworkTables & YOLO
NetworkTables.initialize(server=ROBOT_IP)
sd = NetworkTables.getTable(TABLE_NAME)
model = YOLO(MODEL_PATH)


# --- MJPEG SERVER CLASSES ---
class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle requests in separate threads."""

    daemon_threads = True


class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/video_feed":
            self.send_response(200)
            self.send_header(
                "Content-type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.end_headers()
            try:
                while True:
                    with frame_lock:
                        if latest_frame is None:
                            continue
                        # Encode to JPEG
                        _, encoded_img = cv2.imencode(".jpg", latest_frame)
                        content = encoded_img.tobytes()

                    # Write the MJPEG frame
                    self.wfile.write(b"--frame\r\n")
                    self.send_header("Content-type", "image/jpeg")
                    self.send_header("Content-length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.03)  # Limit stream to ~30 FPS to save CPU
            except Exception as e:
                print(f"Client disconnected: {e}")
        else:
            self.send_error(404)


# --- MAIN LOOP ---
def run_vision():
    global latest_frame
    cap = cv2.VideoCapture(0)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # YOLO Inference
        results = model(frame, conf=0.5, verbose=False)

        # NetworkTables Logic
        names, box_data = [], []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                names.append(label)
                x, y, w, h = box.xywh[0].tolist()

                # Normalization
                box_data.extend(
                    [
                        (x - (frame_width / 2)) / (frame_width / 2),
                        (y - (frame_height / 2)) / (frame_height / 2),
                        w / frame_width,
                        h / frame_height,
                    ]
                )

        sd.putStringArray("Labels", names)
        sd.putNumberArray("Boxes", box_data)
        sd.putNumber("LastUpdate", time.time())

        # Update the global frame for the HTTP server
        annotated_frame = results[0].plot()
        with frame_lock:
            latest_frame = annotated_frame.copy()


# Start HTTP Server in a background thread
server = ThreadedHTTPServer(("0.0.0.0", HTTP_PORT), MJPEGHandler)
server_thread = threading.Thread(target=server.serve_forever)
server_thread.daemon = True
server_thread.start()

print(f"Server started at http://localhost:{HTTP_PORT}/video_feed")

# Run vision in the main thread
try:
    run_vision()
except KeyboardInterrupt:
    server.shutdown()
