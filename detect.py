# # import io
# # import cv2
# # import torch
# # import onnxruntime as ort
# # import numpy as np
# # from flask import Flask, request, jsonify

# # app = Flask(__name__)

# # # Load ONNX model
# # session = ort.InferenceSession("yolov5s.onnx", providers=["CPUExecutionProvider"])
# # input_name = session.get_inputs()[0].name
# # output_name = session.get_outputs()[0].name

# # # Load class names (COCO dataset)
# # with open("data/coco.names") as f:
# #     CLASS_NAMES = [line.strip() for line in f.readlines()]

# # def preprocess(image):
# #     img = cv2.resize(image, (640, 640))
# #     img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR → RGB, HWC → CHW
# #     img = np.ascontiguousarray(img, dtype=np.float32)
# #     img /= 255.0
# #     return img[np.newaxis, ...]

# # @app.route("/detect", methods=["POST"])
# # def detect():
# #     file = request.files["frame"]
# #     img_bytes = file.read()
# #     np_arr = np.frombuffer(img_bytes, np.uint8)
# #     img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

# #     # Preprocess and run inference
# #     inp = preprocess(img)
# #     preds = session.run([output_name], {input_name: inp})[0][0]

# #     detections = []
# #     for *box, conf, cls in preds:
# #         if conf > 0.5:  # confidence threshold
# #             x1, y1, x2, y2 = map(int, box)
# #             detections.append({
# #                 "class": CLASS_NAMES[int(cls)],
# #                 "confidence": float(conf),
# #                 "bbox": [x1, y1, x2, y2]
# #             })

# #     return jsonify({"detections": detections})

# # if __name__ == "__main__":
# #     app.run(host="0.0.0.0", port=5000)

# import io
# import cv2
# import torch
# import onnxruntime as ort
# import numpy as np
# import base64
# import traceback
# from flask import Flask, request, jsonify
# from flask_cors import CORS

# app = Flask(__name__)
# CORS(app)

# # Global variables for model
# session = None
# CLASS_NAMES = []

# def initialize_model():
#     """Initialize the ONNX model and class names"""
#     global session, CLASS_NAMES
#     try:
#         print("Loading ONNX model...")
#         session = ort.InferenceSession("yolov5s.onnx", providers=["CPUExecutionProvider"])
#         print(f"Model loaded successfully!")
#         print(f"Input shape: {session.get_inputs()[0].shape}")
#         print(f"Output shape: {session.get_outputs()[0].shape}")
        
#         # Load class names
#         print("Loading class names...")
#         with open("data/coco.names", "r") as f:
#             CLASS_NAMES = [line.strip() for line in f.readlines()]
#         print(f"Loaded {len(CLASS_NAMES)} class names")
#         return True
#     except Exception as e:
#         print(f"Error initializing model: {e}")
#         traceback.print_exc()
#         return False

# def preprocess(image):
#     """Preprocess image for YOLOv5"""
#     try:
#         print(f"Original image shape: {image.shape}")
        
#         # Resize to 640x640
#         img = cv2.resize(image, (640, 640))
#         print(f"Resized image shape: {img.shape}")
        
#         # Convert BGR to RGB and change from HWC to CHW
#         img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         img_transposed = img_rgb.transpose(2, 0, 1)  # HWC to CHW
#         print(f"Transposed image shape: {img_transposed.shape}")
        
#         # Convert to float32 and normalize
#         img_normalized = img_transposed.astype(np.float32) / 255.0
        
#         # Add batch dimension
#         img_batch = np.expand_dims(img_normalized, axis=0)
#         print(f"Final preprocessed shape: {img_batch.shape}")
        
#         return img_batch
#     except Exception as e:
#         print(f"Error in preprocessing: {e}")
#         traceback.print_exc()
#         raise

# def simple_postprocess(predictions, img_width, img_height):
#     """Simple postprocessing for debugging"""
#     try:
#         print(f"Predictions shape: {predictions.shape}")
#         print(f"Original image size: {img_width}x{img_height}")
        
#         detections = []
        
#         # For YOLOv5, predictions shape is usually [1, 25200, 85]
#         # 85 = 4 (bbox) + 1 (objectness) + 80 (classes for COCO)
#         if len(predictions.shape) == 3:
#             predictions = predictions[0]  # Remove batch dimension
        
#         print(f"Processing {predictions.shape[0]} predictions...")
        
#         detected_count = 0
#         for i, pred in enumerate(predictions):
#             if len(pred) < 85:  # Make sure we have enough elements
#                 continue
                
#             # Extract bbox and confidence
#             x_center, y_center, width, height = pred[0:4]
#             confidence = pred[4]  # objectness score
            
#             if confidence > 0.3:  # Lower threshold for debugging
#                 # Get the class with highest probability
#                 class_scores = pred[5:85]  # 80 classes
#                 class_id = np.argmax(class_scores)
#                 class_confidence = class_scores[class_id]
                
#                 # Final confidence
#                 final_confidence = confidence * class_confidence
                
#                 if final_confidence > 0.3:  # Lower threshold for debugging
#                     # Convert from normalized coordinates to pixel coordinates
#                     # YOLOv5 outputs are already in pixel coordinates relative to 640x640
#                     x1 = int((x_center - width/2) * img_width / 640)
#                     y1 = int((y_center - height/2) * img_height / 640)
#                     w = int(width * img_width / 640)
#                     h = int(height * img_height / 640)
                    
#                     # Clamp to image boundaries
#                     x1 = max(0, min(x1, img_width - 1))
#                     y1 = max(0, min(y1, img_height - 1))
#                     w = max(1, min(w, img_width - x1))
#                     h = max(1, min(h, img_height - y1))
                    
#                     if class_id < len(CLASS_NAMES):
#                         detections.append({
#                             "label": CLASS_NAMES[class_id],
#                             "conf": float(final_confidence),
#                             "bbox": [x1, y1, w, h]
#                         })
#                         detected_count += 1
                        
#                         if detected_count <= 3:  # Print first few detections for debugging
#                             print(f"Detection {detected_count}: {CLASS_NAMES[class_id]} ({final_confidence:.2f}) at [{x1},{y1},{w},{h}]")
        
#         print(f"Found {len(detections)} detections")
#         return detections
        
#     except Exception as e:
#         print(f"Error in postprocessing: {e}")
#         traceback.print_exc()
#         return []

# @app.route("/test", methods=["GET"])
# def test():
#     """Test endpoint to check if server is working"""
#     return jsonify({
#         "status": "OK",
#         "model_loaded": session is not None,
#         "classes_loaded": len(CLASS_NAMES)
#     })

# @app.route("/detect", methods=["POST", "OPTIONS"])
# def detect():
#     if request.method == "OPTIONS":
#         return "", 200
        
#     try:
#         print("=" * 50)
#         print("New detection request received")
        
#         # Check if model is loaded
#         if session is None:
#             print("Model not loaded, initializing...")
#             if not initialize_model():
#                 return jsonify({"error": "Failed to load model"}), 500
        
#         # Parse request
#         data = request.get_json()
#         if not data or 'image' not in data:
#             return jsonify({"error": "No image data provided"}), 400
            
#         image_data = data['image']
#         print(f"Received image data length: {len(image_data)}")
        
#         # Remove data URL prefix if present
#         if image_data.startswith('data:image'):
#             image_data = image_data.split(',')[1]
#             print("Removed data URL prefix")
        
#         # Decode base64 image
#         try:
#             img_bytes = base64.b64decode(image_data)
#             print(f"Decoded image bytes: {len(img_bytes)}")
#         except Exception as e:
#             return jsonify({"error": f"Failed to decode base64: {str(e)}"}), 400
        
#         # Convert to OpenCV image
#         np_arr = np.frombuffer(img_bytes, np.uint8)
#         img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
#         if img is None:
#             return jsonify({"error": "Could not decode image"}), 400
        
#         img_height, img_width = img.shape[:2]
#         print(f"Image decoded successfully: {img_width}x{img_height}")
        
#         # Preprocess image
#         try:
#             input_tensor = preprocess(img)
#         except Exception as e:
#             return jsonify({"error": f"Preprocessing failed: {str(e)}"}), 500
        
#         # Run inference
#         try:
#             print("Running inference...")
#             input_name = session.get_inputs()[0].name
#             output_name = session.get_outputs()[0].name
#             predictions = session.run([output_name], {input_name: input_tensor})[0]
#             print("Inference completed successfully")
#         except Exception as e:
#             return jsonify({"error": f"Inference failed: {str(e)}"}), 500
        
#         # Postprocess predictions
#         try:
#             detections = simple_postprocess(predictions, img_width, img_height)
#         except Exception as e:
#             return jsonify({"error": f"Postprocessing failed: {str(e)}"}), 500
        
#         print(f"Returning {len(detections)} detections")
#         return jsonify(detections)
        
#     except Exception as e:
#         print(f"Unexpected error in detect(): {e}")
#         traceback.print_exc()
#         return jsonify({"error": f"Internal server error: {str(e)}"}), 500

# # Initialize model on startup
# if __name__ == "__main__":
#     print("Starting Flask server...")
#     if initialize_model():
#         print("Model initialized successfully!")
#     else:
#         print("Warning: Model initialization failed!")
    
#     app.run(host="0.0.0.0", port=5000, debug=True)




# # import torch
# # import cv2
# # import numpy as np
# # from flask import Flask, Response

# # app = Flask(__name__)

# # # Load YOLOv5 model locally
# # model = torch.hub.load('.', 'custom', path='yolov5s.pt', source='local')

# # # Use default COCO labels
# # with open("data/coco.names") as f:
# #     class_names = f.read().splitlines()

# # # Video source (0 = webcam)
# # cap = cv2.VideoCapture(0)

# # def generate_frames():
# #     while True:
# #         success, frame = cap.read()
# #         if not success:
# #             break

# #         # Run YOLO inference
# #         results = model(frame)

# #         # Convert results to pandas dataframe
# #         df = results.pandas().xyxy[0]

# #         # Draw bounding boxes
# #         for _, row in df.iterrows():
# #             x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
# #             conf, cls = row['confidence'], int(row['class'])
# #             label = f"{class_names[cls]} {conf:.2f}"

# #             cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
# #             cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# #         # Encode frame as JPEG
# #         _, buffer = cv2.imencode('.jpg', frame)
# #         frame = buffer.tobytes()

# #         # Stream frame to frontend
# #         yield (b'--frame\r\n'
# #                b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# # @app.route('/video_feed')
# # def video_feed():
# #     return Response(generate_frames(),
# #                     mimetype='multipart/x-mixed-replace; boundary=frame')

# # if __name__ == "__main__":
# #     app.run(host="0.0.0.0", port=5000, debug=False)





# # import argparse
# # import torch
# # import cv2

# # def run(weights="yolov5s.pt", source=0, conf_thres=0.25):
# #     # Load YOLOv5 model (directly from Ultralytics package, no torch.hub needed)
# #     model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True) if weights == "yolov5s.pt" else torch.load(weights)
# #     if not hasattr(model, 'names'):
# #         model.names = [str(i) for i in range(1000)]  # fallback

# #     # OpenCV video source
# #     cap = cv2.VideoCapture(source)
# #     if not cap.isOpened():
# #         print(f"Error: Cannot open camera/source {source}")
# #         return

# #     print("✅ Starting object detection... Press 'q' to quit.")
# #     while True:
# #         ret, frame = cap.read()
# #         if not ret:
# #             print("⚠️ Failed to grab frame.")
# #             break

# #         # Inference
# #         results = model(frame)

# #         # Render results on frame
# #         annotated_frame = results.render()[0]

# #         cv2.imshow("YOLOv5 Detection", annotated_frame)

# #         if cv2.waitKey(1) & 0xFF == ord('q'):
# #             break

# #     cap.release()
# #     cv2.destroyAllWindows()


# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--weights", type=str, default="yolov5s.pt", help="model path")
# #     parser.add_argument("--source", type=str, default="0", help="camera index or video/image path")
# #     opt = parser.parse_args()

# #     # Convert source to int if webcam index
# #     try:
# #         source = int(opt.source)
# #     except ValueError:
# #         source = opt.source

# #     run(weights=opt.weights, source=source)

# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Run YOLOv5 detection inference on images, videos, directories, globs, YouTube, webcam, streams, etc.

Usage - sources:
    $ python detect.py --weights yolov5s.pt --source 0                               # webcam
                                                     img.jpg                         # image
                                                     vid.mp4                         # video
                                                     screen                          # screenshot
                                                     path/                           # directory
                                                     list.txt                        # list of images
                                                     list.streams                    # list of streams
                                                     'path/*.jpg'                    # glob
                                                     'https://youtu.be/LNwODJXcvt4'  # YouTube
                                                     'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream

Usage - formats:
    $ python detect.py --weights yolov5s.pt                 # PyTorch
                                 yolov5s.torchscript        # TorchScript
                                 yolov5s.onnx               # ONNX Runtime or OpenCV DNN with --dnn
                                 yolov5s_openvino_model     # OpenVINO
                                 yolov5s.engine             # TensorRT
                                 yolov5s.mlpackage          # CoreML (macOS-only)
                                 yolov5s_saved_model        # TensorFlow SavedModel
                                 yolov5s.pb                 # TensorFlow GraphDef
                                 yolov5s.tflite             # TensorFlow Lite
                                 yolov5s_edgetpu.tflite     # TensorFlow Edge TPU
                                 yolov5s_paddle_model       # PaddlePaddle
"""


import argparse
import csv
import os
import platform
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from ultralytics.utils.plotting import Annotator, colors, save_one_box

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (
    LOGGER,
    Profile,
    check_file,
    check_img_size,
    check_imshow,
    check_requirements,
    colorstr,
    cv2,
    increment_path,
    non_max_suppression,
    print_args,
    scale_boxes,
    strip_optimizer,
    xyxy2xywh,
)
from utils.torch_utils import select_device, smart_inference_mode


@smart_inference_mode()
def run(
    weights=ROOT / "yolov5s.pt",  # model path or triton URL
    source=ROOT / "data/images",  # file/dir/URL/glob/screen/0(webcam)
    data=ROOT / "data/coco128.yaml",  # dataset.yaml path
    imgsz=(640, 640),  # inference size (height, width)
    conf_thres=0.25,  # confidence threshold
    iou_thres=0.45,  # NMS IOU threshold
    max_det=1000,  # maximum detections per image
    device="",  # cuda device, i.e. 0 or 0,1,2,3 or cpu
    view_img=False,  # show results
    save_txt=False,  # save results to *.txt
    save_format=0,  # save boxes coordinates in YOLO format or Pascal-VOC format (0 for YOLO and 1 for Pascal-VOC)
    save_csv=False,  # save results in CSV format
    save_conf=False,  # save confidences in --save-txt labels
    save_crop=False,  # save cropped prediction boxes
    nosave=False,  # do not save images/videos
    classes=None,  # filter by class: --class 0, or --class 0 2 3
    agnostic_nms=False,  # class-agnostic NMS
    augment=False,  # augmented inference
    visualize=False,  # visualize features
    update=False,  # update all models
    project=ROOT / "runs/detect",  # save results to project/name
    name="exp",  # save results to project/name
    exist_ok=False,  # existing project/name ok, do not increment
    line_thickness=3,  # bounding box thickness (pixels)
    hide_labels=False,  # hide labels
    hide_conf=False,  # hide confidences
    half=False,  # use FP16 half-precision inference
    dnn=False,  # use OpenCV DNN for ONNX inference
    vid_stride=1,  # video frame-rate stride
):
    """
    Runs YOLOv5 detection inference on various sources like images, videos, directories, streams, etc.

    Args:
        weights (str | Path): Path to the model weights file or a Triton URL. Default is 'yolov5s.pt'.
        source (str | Path): Input source, which can be a file, directory, URL, glob pattern, screen capture, or webcam
            index. Default is 'data/images'.
        data (str | Path): Path to the dataset YAML file. Default is 'data/coco128.yaml'.
        imgsz (tuple[int, int]): Inference image size as a tuple (height, width). Default is (640, 640).
        conf_thres (float): Confidence threshold for detections. Default is 0.25.
        iou_thres (float): Intersection Over Union (IOU) threshold for non-max suppression. Default is 0.45.
        max_det (int): Maximum number of detections per image. Default is 1000.
        device (str): CUDA device identifier (e.g., '0' or '0,1,2,3') or 'cpu'. Default is an empty string, which uses the
            best available device.
        view_img (bool): If True, display inference results using OpenCV. Default is False.
        save_txt (bool): If True, save results in a text file. Default is False.
        save_csv (bool): If True, save results in a CSV file. Default is False.
        save_conf (bool): If True, include confidence scores in the saved results. Default is False.
        save_crop (bool): If True, save cropped prediction boxes. Default is False.
        nosave (bool): If True, do not save inference images or videos. Default is False.
        classes (list[int]): List of class indices to filter detections by. Default is None.
        agnostic_nms (bool): If True, perform class-agnostic non-max suppression. Default is False.
        augment (bool): If True, use augmented inference. Default is False.
        visualize (bool): If True, visualize feature maps. Default is False.
        update (bool): If True, update all models' weights. Default is False.
        project (str | Path): Directory to save results. Default is 'runs/detect'.
        name (str): Name of the current experiment; used to create a subdirectory within 'project'. Default is 'exp'.
        exist_ok (bool): If True, existing directories with the same name are reused instead of being incremented. Default is
            False.
        line_thickness (int): Thickness of bounding box lines in pixels. Default is 3.
        hide_labels (bool): If True, do not display labels on bounding boxes. Default is False.
        hide_conf (bool): If True, do not display confidence scores on bounding boxes. Default is False.
        half (bool): If True, use FP16 half-precision inference. Default is False.
        dnn (bool): If True, use OpenCV DNN backend for ONNX inference. Default is False.
        vid_stride (int): Stride for processing video frames, to skip frames between processing. Default is 1.

    Returns:
        None

    Examples:
        ```python
        from ultralytics import run

        # Run inference on an image
        run(source='data/images/example.jpg', weights='yolov5s.pt', device='0')

        # Run inference on a video with specific confidence threshold
        run(source='data/videos/example.mp4', weights='yolov5s.pt', conf_thres=0.4, device='0')
        ```
    """
    source = str(source)
    save_img = not nosave and not source.endswith(".txt")  # save inference images
    is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
    is_url = source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    webcam = source.isnumeric() or source.endswith(".streams") or (is_url and not is_file)
    screenshot = source.lower().startswith("screen")
    if is_url and is_file:
        source = check_file(source)  # download

    # Directories
    save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)  # increment run
    (save_dir / "labels" if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

    # Load model
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)  # check image size

    # Dataloader
    bs = 1  # batch_size
    if webcam:
        view_img = check_imshow(warn=True)
        dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
        bs = len(dataset)
    elif screenshot:
        dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
    vid_path, vid_writer = [None] * bs, [None] * bs

    # Run inference
    model.warmup(imgsz=(1 if pt or model.triton else bs, 3, *imgsz))  # warmup
    seen, windows, dt = 0, [], (Profile(device=device), Profile(device=device), Profile(device=device))
    for path, im, im0s, vid_cap, s in dataset:
        with dt[0]:
            im = torch.from_numpy(im).to(model.device)
            im = im.half() if model.fp16 else im.float()  # uint8 to fp16/32
            im /= 255  # 0 - 255 to 0.0 - 1.0
            if len(im.shape) == 3:
                im = im[None]  # expand for batch dim
            if model.xml and im.shape[0] > 1:
                ims = torch.chunk(im, im.shape[0], 0)

        # Inference
        with dt[1]:
            visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
            if model.xml and im.shape[0] > 1:
                pred = None
                for image in ims:
                    if pred is None:
                        pred = model(image, augment=augment, visualize=visualize).unsqueeze(0)
                    else:
                        pred = torch.cat((pred, model(image, augment=augment, visualize=visualize).unsqueeze(0)), dim=0)
                pred = [pred, None]
            else:
                pred = model(im, augment=augment, visualize=visualize)
        # NMS
        with dt[2]:
            pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)

        # Second-stage classifier (optional)
        # pred = utils.general.apply_classifier(pred, classifier_model, im, im0s)

        # Define the path for the CSV file
        csv_path = save_dir / "predictions.csv"

        # Create or append to the CSV file
        def write_to_csv(image_name, prediction, confidence):
            """Writes prediction data for an image to a CSV file, appending if the file exists."""
            data = {"Image Name": image_name, "Prediction": prediction, "Confidence": confidence}
            file_exists = os.path.isfile(csv_path)
            with open(csv_path, mode="a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(data)

        # Process predictions
        for i, det in enumerate(pred):  # per image
            seen += 1
            if webcam:  # batch_size >= 1
                p, im0, frame = path[i], im0s[i].copy(), dataset.count
                s += f"{i}: "
            else:
                p, im0, frame = path, im0s.copy(), getattr(dataset, "frame", 0)

            p = Path(p)  # to Path
            save_path = str(save_dir / p.name)  # im.jpg
            txt_path = str(save_dir / "labels" / p.stem) + ("" if dataset.mode == "image" else f"_{frame}")  # im.txt
            s += "{:g}x{:g} ".format(*im.shape[2:])  # print string
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            imc = im0.copy() if save_crop else im0  # for save_crop
            annotator = Annotator(im0, line_width=line_thickness, example=str(names))
            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, 5].unique():
                    n = (det[:, 5] == c).sum()  # detections per class
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    c = int(cls)  # integer class
                    label = names[c] if hide_conf else f"{names[c]}"
                    confidence = float(conf)
                    confidence_str = f"{confidence:.2f}"

                    if save_csv:
                        write_to_csv(p.name, label, confidence_str)

                    if save_txt:  # Write to file
                        if save_format == 0:
                            coords = (
                                (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                            )  # normalized xywh
                        else:
                            coords = (torch.tensor(xyxy).view(1, 4) / gn).view(-1).tolist()  # xyxy
                        line = (cls, *coords, conf) if save_conf else (cls, *coords)  # label format
                        with open(f"{txt_path}.txt", "a") as f:
                            f.write(("%g " * len(line)).rstrip() % line + "\n")

                    if save_img or save_crop or view_img:  # Add bbox to image
                        c = int(cls)  # integer class
                        label = None if hide_labels else (names[c] if hide_conf else f"{names[c]} {conf:.2f}")
                        annotator.box_label(xyxy, label, color=colors(c, True))
                    if save_crop:
                        save_one_box(xyxy, imc, file=save_dir / "crops" / names[c] / f"{p.stem}.jpg", BGR=True)

            # Stream results
            im0 = annotator.result()
            if view_img:
                if platform.system() == "Linux" and p not in windows:
                    windows.append(p)
                    cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
                    cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
                cv2.imshow(str(p), im0)
                cv2.waitKey(1)  # 1 millisecond

            # Save results (image with detections)
            if save_img:
                if dataset.mode == "image":
                    cv2.imwrite(save_path, im0)
                else:  # 'video' or 'stream'
                    if vid_path[i] != save_path:  # new video
                        vid_path[i] = save_path
                        if isinstance(vid_writer[i], cv2.VideoWriter):
                            vid_writer[i].release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                        save_path = str(Path(save_path).with_suffix(".mp4"))  # force *.mp4 suffix on results videos
                        vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    vid_writer[i].write(im0)

        # Print time (inference-only)
        LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{dt[1].dt * 1e3:.1f}ms")

    # Print results
    t = tuple(x.t / seen * 1e3 for x in dt)  # speeds per image
    LOGGER.info(f"Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *imgsz)}" % t)
    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ""
        LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
    if update:
        strip_optimizer(weights[0])  # update model (to fix SourceChangeWarning)


def parse_opt():
    """
    Parse command-line arguments for YOLOv5 detection, allowing custom inference options and model configurations.

    Args:
        --weights (str | list[str], optional): Model path or Triton URL. Defaults to ROOT / 'yolov5s.pt'.
        --source (str, optional): File/dir/URL/glob/screen/0(webcam). Defaults to ROOT / 'data/images'.
        --data (str, optional): Dataset YAML path. Provides dataset configuration information.
        --imgsz (list[int], optional): Inference size (height, width). Defaults to [640].
        --conf-thres (float, optional): Confidence threshold. Defaults to 0.25.
        --iou-thres (float, optional): NMS IoU threshold. Defaults to 0.45.
        --max-det (int, optional): Maximum number of detections per image. Defaults to 1000.
        --device (str, optional): CUDA device, i.e., '0' or '0,1,2,3' or 'cpu'. Defaults to "".
        --view-img (bool, optional): Flag to display results. Defaults to False.
        --save-txt (bool, optional): Flag to save results to *.txt files. Defaults to False.
        --save-csv (bool, optional): Flag to save results in CSV format. Defaults to False.
        --save-conf (bool, optional): Flag to save confidences in labels saved via --save-txt. Defaults to False.
        --save-crop (bool, optional): Flag to save cropped prediction boxes. Defaults to False.
        --nosave (bool, optional): Flag to prevent saving images/videos. Defaults to False.
        --classes (list[int], optional): List of classes to filter results by, e.g., '--classes 0 2 3'. Defaults to None.
        --agnostic-nms (bool, optional): Flag for class-agnostic NMS. Defaults to False.
        --augment (bool, optional): Flag for augmented inference. Defaults to False.
        --visualize (bool, optional): Flag for visualizing features. Defaults to False.
        --update (bool, optional): Flag to update all models in the model directory. Defaults to False.
        --project (str, optional): Directory to save results. Defaults to ROOT / 'runs/detect'.
        --name (str, optional): Sub-directory name for saving results within --project. Defaults to 'exp'.
        --exist-ok (bool, optional): Flag to allow overwriting if the project/name already exists. Defaults to False.
        --line-thickness (int, optional): Thickness (in pixels) of bounding boxes. Defaults to 3.
        --hide-labels (bool, optional): Flag to hide labels in the output. Defaults to False.
        --hide-conf (bool, optional): Flag to hide confidences in the output. Defaults to False.
        --half (bool, optional): Flag to use FP16 half-precision inference. Defaults to False.
        --dnn (bool, optional): Flag to use OpenCV DNN for ONNX inference. Defaults to False.
        --vid-stride (int, optional): Video frame-rate stride, determining the number of frames to skip in between
            consecutive frames. Defaults to 1.

    Returns:
        argparse.Namespace: Parsed command-line arguments as an argparse.Namespace object.

    Example:
        ```python
        from ultralytics import YOLOv5
        args = YOLOv5.parse_opt()
        ```
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", type=str, default=ROOT / "yolov5s.pt", help="model path or triton URL")
    parser.add_argument("--source", type=str, default=ROOT / "data/images", help="file/dir/URL/glob/screen/0(webcam)")
    parser.add_argument("--data", type=str, default=ROOT / "data/coco128.yaml", help="(optional) dataset.yaml path")
    parser.add_argument("--imgsz", "--img", "--img-size", nargs="+", type=int, default=[640], help="inference size h,w")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=1000, help="maximum detections per image")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument("--save-txt", action="store_true", help="save results to *.txt")
    parser.add_argument(
        "--save-format",
        type=int,
        default=0,
        help="whether to save boxes coordinates in YOLO format or Pascal-VOC format when save-txt is True, 0 for YOLO and 1 for Pascal-VOC",
    )
    parser.add_argument("--save-csv", action="store_true", help="save results in CSV format")
    parser.add_argument("--save-conf", action="store_true", help="save confidences in --save-txt labels")
    parser.add_argument("--save-crop", action="store_true", help="save cropped prediction boxes")
    parser.add_argument("--nosave", action="store_true", help="do not save images/videos")
    parser.add_argument("--classes", nargs="+", type=int, help="filter by class: --classes 0, or --classes 0 2 3")
    parser.add_argument("--agnostic-nms", action="store_true", help="class-agnostic NMS")
    parser.add_argument("--augment", action="store_true", help="augmented inference")
    parser.add_argument("--visualize", action="store_true", help="visualize features")
    parser.add_argument("--update", action="store_true", help="update all models")
    parser.add_argument("--project", default=ROOT / "runs/detect", help="save results to project/name")
    parser.add_argument("--name", default="exp", help="save results to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--line-thickness", default=3, type=int, help="bounding box thickness (pixels)")
    parser.add_argument("--hide-labels", default=False, action="store_true", help="hide labels")
    parser.add_argument("--hide-conf", default=False, action="store_true", help="hide confidences")
    parser.add_argument("--half", action="store_true", help="use FP16 half-precision inference")
    parser.add_argument("--dnn", action="store_true", help="use OpenCV DNN for ONNX inference")
    parser.add_argument("--vid-stride", type=int, default=1, help="video frame-rate stride")
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    print_args(vars(opt))
    return opt


def main(opt):
    """
    Executes YOLOv5 model inference based on provided command-line arguments, validating dependencies before running.

    Args:
        opt (argparse.Namespace): Command-line arguments for YOLOv5 detection. See function `parse_opt` for details.

    Returns:
        None

    Note:
        This function performs essential pre-execution checks and initiates the YOLOv5 detection process based on user-specified
        options. Refer to the usage guide and examples for more information about different sources and formats at:
        https://github.com/ultralytics/ultralytics

    Example usage:

    ```python
    if __name__ == "__main__":
        opt = parse_opt()
        main(opt)
    ```
    """
    check_requirements(ROOT / "requirements.txt", exclude=("tensorboard", "thop"))
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)