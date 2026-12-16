"""
AI 375 Computer Vision - Assignment 2
Live small-object detection with the fine-tuned YOLOv8 model
Muhammad Mohib Bhatti

Put this file, best.pt and (optionally) a drone/traffic video in one folder, then:

    python live_demo.py drone.mp4     a video file, played like a live stream
    python live_demo.py 0             your webcam

Keys:  R = record 18 seconds to demo_video.mp4      Q = quit
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

WINDOW = "YOLOv8 small object detection  (R = record, Q = quit)"
REC_FPS = 20
# one colour (B, G, R) for each of the 10 VisDrone classes
COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238),
          (23, 138, 0), (226, 76, 106), (71, 70, 236), (120, 90, 60), (110, 110, 110)]


def label_box(img, text, x, y, color, scale=0.45):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(x, img.shape[1] - w - 2))
    y = y - 4 if y - h - 6 > 0 else y + h + 6
    cv2.rectangle(img, (x, y - h - 3), (x + w + 2, y + 3), color, -1)
    cv2.putText(img, text, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Live YOLOv8 detection demo")
    ap.add_argument("source", nargs="?", default="0", help="video file, or camera number (0 = webcam)")
    here = Path(__file__).parent          # best.pt next to the script, or in weights/ as in the repository
    best = here / "best.pt" if (here / "best.pt").exists() else here / "weights" / "best.pt"
    ap.add_argument("--weights", default=str(best))
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seconds", type=float, default=18, help="length of the recording")
    ap.add_argument("--out", default="demo_video.mp4")
    a = ap.parse_args()

    is_cam = a.source.isdigit()
    if not is_cam and not Path(a.source).exists():
        sys.exit(f"Video not found: {a.source}")
    if not Path(a.weights).exists():
        sys.exit(f"Model not found: {a.weights}\nPut best.pt in the same folder as this script.")

    model = YOLO(a.weights)
    if is_cam and sys.platform == "win32":
        cap = cv2.VideoCapture(int(a.source), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(int(a.source) if is_cam else a.source)
    if is_cam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("Could not open the camera or video.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30

    writer, rec_start, written, saved_until = None, 0.0, 0, 0.0
    fps, prev = 0.0, time.time()
    start, pos = time.time(), 0

    while True:
        if not is_cam:
            # behave like a live stream: wait for the next frame, or skip the ones that passed while we were busy
            time.sleep(max(0, start + pos / src_fps - time.time()))
            due = int((time.time() - start) * src_fps)
            while pos < due and cap.grab():
                pos += 1
        ok, frame = cap.read()
        pos += 1
        if not ok:
            if is_cam or pos <= 1:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # play the video again
            start, pos = time.time(), 0
            continue
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])))

        result = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        view = frame.copy()
        boxes = result.boxes.data.cpu().numpy()
        for x1, y1, x2, y2, conf, cls in boxes:
            color = COLORS[int(cls) % len(COLORS)]
            cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label_box(view, f"{model.names[int(cls)]} {conf:.2f}", int(x1), int(y1), color)

        now = time.time()
        inst = 1.0 / max(now - prev, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        prev = now
        cv2.rectangle(view, (0, 0), (290, 36), (0, 0, 0), -1)
        cv2.putText(view, f"FPS: {fps:4.1f}   Objects: {len(boxes)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        if writer is not None:
            # repeat frames if needed so that the video plays at real speed
            while written < int((now - rec_start) * REC_FPS) + 1:
                writer.write(view)
                written += 1
            if now - rec_start >= a.seconds:
                writer.release()
                writer, saved_until = None, now + 5
                print("Saved", Path(a.out).resolve())

        shown = view.copy()   # status text is shown on screen only, not saved
        if writer is not None:
            status = f"REC {now - rec_start:4.1f} / {a.seconds:.0f} s"
        elif now < saved_until:
            status = f"Saved {a.out}"
        else:
            status = "Press R to record"
        label_box(shown, status, 10, shown.shape[0] - 8, (40, 40, 200), 0.6)
        cv2.imshow(WINDOW, shown)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r") and writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (view.shape[1], view.shape[0]))
            rec_start, written = time.time(), 0
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    if writer is not None:
        writer.release()
        print("Saved", Path(a.out).resolve())
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
