# from flask import Flask, Response
# import cv2
# import torch
# import json
# from pathlib import Path
# from models.common import DetectMultiBackend
# from utils.general import check_img_size, non_max_suppression, scale_boxes
# from utils.torch_utils import select_device, smart_inference_mode
# from ultralytics.utils.plotting import Annotator, colors

# # YOLOv5 root
# FILE = Path(__file__).resolve()
# ROOT = FILE.parents[0]

# # Flask app
# app = Flask(__name__)

# # Load model
# device = select_device('')
# model = DetectMultiBackend(ROOT / "yolov5s.pt", device=device, fp16=False)
# stride, names, pt = model.stride, model.names, model.pt
# imgsz = check_img_size((640, 640), s=stride)
# model.warmup(imgsz=(1, 3, *imgsz))

# # Video capture
# cap = cv2.VideoCapture(0)

# def gen_frames():
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         # Preprocess
#         im = cv2.resize(frame, imgsz)
#         im = torch.from_numpy(im).to(model.device)
#         im = im.permute(2, 0, 1).float() / 255.0
#         im = im.unsqueeze(0)

#         # Inference
#         pred = model(im)
#         pred = non_max_suppression(pred, 0.25, 0.45)

#         # Prepare JSON output
#         results_json = []
#         for det in pred:
#             if len(det):
#                 det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape).round()
#                 for *xyxy, conf, cls in reversed(det):
#                     results_json.append({
#                         "class": names[int(cls)],
#                         "confidence": float(conf),
#                         "bbox": [int(x.item()) for x in xyxy]
#                     })

#         if results_json:
#             print(json.dumps(results_json, indent=2))  # print detections on terminal

#         # Annotate frame
#         annotator = Annotator(frame, line_width=3, example=str(names))
#         for det in pred:
#             if len(det):
#                 det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape).round()
#                 for *xyxy, conf, cls in reversed(det):
#                     c = int(cls)
#                     label = f"{names[c]} {conf:.2f}"
#                     annotator.box_label(xyxy, label, color=colors(c, True))

#         # Encode frame as JPEG
#         ret, buffer = cv2.imencode('.jpg', annotator.result())
#         frame_bytes = buffer.tobytes()
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# @app.route('/video_feed')
# def video_feed():
#     return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# @app.route('/')
# def index():
#     return '<html><body><h1>YOLOv5 Realtime</h1><img src="/video_feed"></body></html>'

# if __name__ == "__main__":
#     app.run(host='0.0.0.0', port=5000)




from flask import Flask, Response, request, render_template_string
import cv2
import torch
import json
import base64
import numpy as np
from pathlib import Path
from models.common import DetectMultiBackend
from utils.general import check_img_size, non_max_suppression, scale_boxes
from utils.torch_utils import select_device
from ultralytics.utils.plotting import Annotator, colors
from datetime import datetime

# YOLOv5 root
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]

# Flask app
app = Flask(__name__)

# Load model
device = select_device('')
model = DetectMultiBackend(ROOT / "yolov5s.pt", device=device, fp16=False)
stride, names, pt = model.stride, model.names, model.pt
imgsz = check_img_size((640, 640), s=stride)
model.warmup(imgsz=(1, 3, *imgsz))

# ----------- Laptop webcam feed -----------
cap = cv2.VideoCapture(0)

def gen_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = run_inference(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ----------- Mobile phone camera feed -----------
latest_mobile_frame = None  # global buffer for latest annotated mobile frame

def run_inference(frame):
    """Run YOLO inference + annotate + print results in terminal + save to JSON"""
    im = cv2.resize(frame, imgsz)
    im = torch.from_numpy(im).to(model.device)
    im = im.permute(2, 0, 1).float() / 255.0
    im = im.unsqueeze(0)

    pred = model(im)
    pred = non_max_suppression(pred, 0.25, 0.45)

    annotator = Annotator(frame, line_width=3, example=str(names))
    results_json = []

    for det in pred:
        if len(det):
            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape).round()
            for *xyxy, conf, cls in reversed(det):
                c = int(cls)
                label = f"{names[c]} {conf:.2f}"
                annotator.box_label(xyxy, label, color=colors(c, True))

                detection = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "class": names[c],
                    "confidence": float(conf),
                    "bbox": [int(x.item()) for x in xyxy]
                }
                results_json.append(detection)

    if results_json:
        # Print to terminal
        print("Detections:", results_json)

        # Append detections to log file
        with open("detections.json", "a") as f:
            for det in results_json:
                f.write(json.dumps(det) + "\n")

    return annotator.result()

@app.route("/mobile")
def mobile_page():
    return render_template_string('''
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <title>YOLOv5 - Mobile Camera</title>
      <style>
        body {
          font-family: Arial, sans-serif;
          background: #111827;
          color: #f3f4f6;
          display: flex;
          flex-direction: column;
          align-items: center;
          margin: 0;
          padding: 1rem;
        }
        h2 {
          margin: 1rem 0;
        }
        video, img {
          border-radius: 12px;
          box-shadow: 0 4px 12px rgba(0,0,0,0.5);
          margin: 0.5rem 0;
          max-width: 95vw;
        }
        .container {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 1rem;
        }
        .note {
          font-size: 0.9rem;
          color: #9ca3af;
        }
      </style>
    </head>
    <body>
      <h2>📱 Mobile Camera - YOLOv5 Detection</h2>
      <div class="container">
        <video id="video" autoplay playsinline width="400" height="300"></video>
        <canvas id="canvas" width="400" height="300" style="display:none;"></canvas>
        <img id="feed" width="400" height="300"/>
      </div>
      <p class="note">Ensure good lighting for smoother detection ⚡</p>
      <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const feed = document.getElementById('feed');

        navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } })
          .then(stream => { video.srcObject = stream; });

        setInterval(() => {
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          const dataUrl = canvas.toDataURL('image/jpeg');
          fetch('/mobile_frame', {
            method: 'POST',
            body: JSON.stringify({ image: dataUrl }),
            headers: { "Content-Type": "application/json" }
          });
          feed.src = '/mobile_feed?' + new Date().getTime();
        }, 300);
      </script>
    </body>
    </html>
    ''')
@app.route("/mobile_frame", methods=["POST"])
def mobile_frame():
    global latest_mobile_frame
    data = request.get_json()
    if "image" not in data:
        return "No image", 400

    img_data = data["image"].split(",")[1]
    frame = cv2.imdecode(np.frombuffer(base64.b64decode(img_data), np.uint8), cv2.IMREAD_COLOR)

    # Run YOLO + annotate
    annotated = run_inference(frame)
    latest_mobile_frame = annotated

    return "OK"

@app.route("/mobile_feed")
def mobile_feed():
    def generate():
        global latest_mobile_frame
        while True:
            if latest_mobile_frame is not None:
                ret, buffer = cv2.imencode('.jpg', latest_mobile_frame)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ----------- Root -----------
@app.route('/')
def index():
    return render_template_string('''
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <title>YOLOv5 Realtime</title>
      <style>
        body {
          font-family: Arial, sans-serif;
          background: #0f172a;
          color: #f8fafc;
          text-align: center;
          margin: 0;
          padding: 2rem;
        }
        h1 {
          font-size: 2.2rem;
          margin-bottom: 1rem;
        }
        .links {
          display: flex;
          justify-content: center;
          gap: 2rem;
          margin-top: 2rem;
        }
        a {
          text-decoration: none;
          background: #2563eb;
          color: white;
          padding: 1rem 2rem;
          border-radius: 12px;
          transition: 0.2s;
          font-weight: bold;
        }
        a:hover {
          background: #1d4ed8;
        }
      </style>
    </head>
    <body>
      <h1>⚡ YOLOv5 Realtime Object Detection</h1>
      <div class="links">
        <a href="/video_feed">🎥 Laptop Webcam</a>
        <a href="/mobile">📱 Mobile Camera</a>
      </div>
    </body>
    </html>
    ''')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
