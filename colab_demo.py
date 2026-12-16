# DEMO VIDEO: your trained model on a drone video, in real time. Saves 18 seconds of the result.
import subprocess, sys, time
from pathlib import Path
import cv2
from IPython.display import Image, display
from google.colab import files
try:
    from ultralytics import YOLO
except ImportError:                                     # a fresh Colab session: install it first
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.242"], check=True)
    from ultralytics import YOLO

best = Path("/content/runs/finetune/weights/best.pt")
if not best.exists():                                   # only needed if Colab was restarted
    print("Choose best.pt (from the results zip, weights folder)")
    best = Path(next(iter(files.upload())))
print("Choose your drone video")
video = next(iter(files.upload()))

model = YOLO(str(best))
cap = cv2.VideoCapture(video)
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
ok, frame = cap.read()
assert ok, "Could not open the video"
model.predict(frame, imgsz=640, verbose=False)          # warm-up
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

writer, preview, written, pos, fps, shown = None, None, 0, 0, 0.0, 0.0
start = clock = prev = time.time()
while time.time() - start < 18:
    # behave like a live camera: wait for the next frame, or drop the ones that are already late
    time.sleep(max(0, clock + pos / src_fps - time.time()))
    while pos < int((time.time() - clock) * src_fps) and cap.grab():
        pos += 1
    ok, frame = cap.read()
    pos += 1
    if not ok:                                          # video ended: play it again
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        clock, pos = time.time(), 0
        continue
    if frame.shape[1] > 1280:
        frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])))

    r = model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
    view = r.plot(line_width=2)                         # boxes, class names, confidence scores
    now = time.time()
    inst, prev = 1 / max(now - prev, 1e-6), now
    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
    cv2.rectangle(view, (0, 0), (290, 36), (0, 0, 0), -1)
    cv2.putText(view, f"FPS: {fps:4.1f}   Objects: {len(r.boxes)}", (10, 25), 0, 0.7, (255, 255, 255), 2)

    if writer is None:
        writer = cv2.VideoWriter("demo_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (view.shape[1], view.shape[0]))
    while written < int((now - start) * 20) + 1:        # keeps the saved video at real speed
        writer.write(view)
        written += 1
    if now - shown > 0.25:                              # small live preview
        picture = Image(data=cv2.imencode(".jpg", cv2.resize(view, None, fx=0.6, fy=0.6))[1].tobytes())
        if preview is None:
            preview = display(picture, display_id=True)
        else:
            preview.update(picture)
        shown = now
writer.release()

# convert to a format that plays everywhere
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "demo_raw.mp4", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "demo_video.mp4"], check=True)
files.download("demo_video.mp4")
