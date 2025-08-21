# Real-time WebRTC Multi-Object Detection

This project demonstrates **real-time multi-object detection** from a phone browser streamed to a laptop browser, overlaying bounding boxes and labels in near real-time. It supports **server mode** (Python backend with ONNX Runtime) and **WASM mode** (ONNX Runtime Web in-browser) for low-resource deployment. Input frames are downscaled to 320×240 and processed at 10–15 FPS, with frame-thinning to drop old frames under load.

## Features
- Real-time WebRTC streaming from phone → browser
- Server-mode (Python + ONNX Runtime) and WASM-mode (ONNX Web)
- Low-resource mode: 320×240, 10–15 FPS, CPU-friendly
- Adaptive frame queue for smooth overlay
- Metrics collection: median & P95 E2E latency, inference latency, FPS, uplink/downlink kbps

## Tech Stack
- **Frontend:** HTML, JS, WebRTC API, ONNX Runtime Web  
- **Backend:** Python 3.9+, aiortc, ONNX Runtime (server mode)  
- **Containerization:** Docker, Docker Compose  
- **Models:** Quantized ONNX MobileNet-SSD / YOLOv5n  
- **Benchmark tools:** Chrome DevTools, ps/top, ifstat/nethogs  

## Installation & Run

```bash
git clone <repo_url>
cd <repo_folder>

# Start locally
./start.sh              # defaults to MODE=wasm
./start.sh --mode server
./start.sh --ngrok       # optional: expose localhost for phone

# Or using Docker
docker-compose up --build
Open http://localhost:3000 on your laptop and scan the displayed QR code with your phone. Allow camera access.

Benchmark
Run a 30s benchmark to produce metrics.json:

bash
Copy
Edit
./bench/run_bench.sh --duration 30 --mode wasm
./bench/run_bench.sh --duration 30 --mode server
Metrics include median & P95 E2E latency, inference latency, FPS, uplink/downlink kbps.

Mode Switch
WASM Mode: On-device inference, low CPU, 10–15 FPS

Server Mode: Backend inference, higher accuracy, requires Python + ONNX Runtime

Set mode via environment variable:

bash
Copy
Edit
export MODE=wasm
export MODE=server
Troubleshooting
Phone not connecting → Ensure same network or use --ngrok

Overlay misaligned → Check timestamps (capture_ts in ms)

High CPU usage → Reduce resolution or switch to WASM mode

Inspect metrics → Chrome DevTools → webrtc-internals

Metrics Example
json
Copy
Edit
{
  "mode": "wasm",
  "median_e2e_latency_ms": 120,
  "p95_e2e_latency_ms": 250,
  "fps": 12,
  "uplink_kbps": 850,
  "downlink_kbps": 900
}
Demo
Watch a 1-minute demo showing live phone stream, overlays, metrics, and tradeoffs on Loom Video.

Report
See report.md for:

Design choices

Low-resource mode

Backpressure strategy

CPU usage

Tradeoffs

License
MIT License © 2025

pgsql
Copy
Edit

I can also create a **more compact and visually appealing version** with badges, code blocks, and sections for `Docker`, `Ngrok`, and `Benchmark Metrics` if you want it ready for GitHub.  

Do you want me to do that?
