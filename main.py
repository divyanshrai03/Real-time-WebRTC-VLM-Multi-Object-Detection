import sys
from pathlib import Path

import torch
from models.common import DetectMultiBackend
from utils.general import check_img_size, non_max_suppression, scale_boxes
from utils.torch_utils import select_device, smart_inference_mode
from ultralytics.utils.plotting import Annotator, colors
import cv2

# Set YOLOv5 root directory
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

@smart_inference_mode()
def run_realtime(weights=ROOT / "yolov5s.pt", imgsz=(640, 640), conf_thres=0.25, iou_thres=0.45, device=""):
    # Load device and model
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, fp16=False)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return

    # Warmup
    model.warmup(imgsz=(1, 3, *imgsz))

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Preprocess
        im = cv2.resize(frame, imgsz)
        im = torch.from_numpy(im).to(model.device)
        im = im.permute(2, 0, 1).float() / 255.0  # HWC to CHW
        im = im.unsqueeze(0)  # add batch dimension

        # Inference
        pred = model(im)
        pred = non_max_suppression(pred, conf_thres, iou_thres)

        # Annotate results
        annotator = Annotator(frame, line_width=3, example=str(names))
        for det in pred:
            if len(det):
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    c = int(cls)
                    label = f"{names[c]} {conf:.2f}"
                    annotator.box_label(xyxy, label, color=colors(c, True))

        # Show image
        cv2.imshow("YOLOv5 Realtime", annotator.result())
        if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_realtime()
