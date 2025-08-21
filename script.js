const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

// Start webcam
navigator.mediaDevices.getUserMedia({ video: true }).then(stream => {
    video.srcObject = stream;
});

video.addEventListener("loadeddata", () => {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    detectLoop();
});

async function detectLoop() {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Convert frame to Blob
    canvas.toBlob(async (blob) => {
        const formData = new FormData();
        formData.append("frame", blob, "frame.jpg");

        try {
            let res = await fetch("http://127.0.0.1:5000/detect", {
                method: "POST",
                body: formData
            });
            let data = await res.json();

            // Draw detections
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            ctx.strokeStyle = "lime";
            ctx.lineWidth = 2;
            ctx.font = "16px Arial";
            ctx.fillStyle = "lime";

            data.detections.forEach(det => {
                let [x1, y1, x2, y2] = det.bbox;
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                ctx.fillText(
                    `${det.class} ${det.confidence.toFixed(2)}`,
                    x1, y1 > 10 ? y1 - 5 : 10
                );
            });

        } catch (err) {
            console.error(err);
        }

        // Run detection every 200ms
        setTimeout(detectLoop, 200);
    }, "image/jpeg");
}
