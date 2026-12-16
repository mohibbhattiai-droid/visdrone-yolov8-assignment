AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model
Student: Muhammad Mohib Bhatti

1. DATASET DETAILS
VisDrone2019-DET (drone images), official splits, full (no subset):
  train: 6471 images, 343204 objects
  val  : 548 images, 38759 objects
  test : 1610 images, 75102 objects
Classes (10): pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor
Source: https://github.com/VisDrone/VisDrone-Dataset
Downloaded from the Ultralytics mirror of the official zips: https://github.com/ultralytics/assets/releases/download/v0.0.0

2. PREPROCESSING STEPS
- Annotations converted to YOLO format (class cx cy w h, normalised).
- Ignored regions (category 0) and "others" (category 11) removed; boxes clipped to the image.
- Train and val images resized so the long side is 640 px. Test images are unchanged.
- Test data was never used for training or for choosing the model.

3. COMPARISON METHOD
The baseline uses COCO classes, so both models are compared on 6 shared classes:
person (pedestrian+people), bicycle, car (car+van), motorcycle (motor), bus, truck.
Detections on tricycles are ignored for both models. Same test images, same image size (640).
The fine-tuned model is also reported on all 10 classes.

4. EXECUTION ENVIRONMENT
Google Colab
  GPU: Tesla T4
  CUDA: 13.0
  Python: 3.13.18
  OS: Linux-6.6.159+-x86_64-with-glibc2.39
  torch: 2.14.1+cu130
  torchvision: 0.29.1+cu130
  ultralytics: 8.4.242
  opencv-python: 4.14.0
  numpy: 2.4.6
  pandas: 2.2.3
  matplotlib: 3.10.0

5. REQUIRED LIBRARIES
See requirements.txt (main one: pip install ultralytics==8.4.242)

6. RANDOM SEED
42 (Python, NumPy, PyTorch and Ultralytics training, deterministic=True).
Small differences between GPU runs are still possible.

7. TRAINING CONFIGURATION (full file: training/args.yaml)
model=yolov8n.pt, imgsz=640, epochs=20, batch=16, optimizer=AdamW,
lr0=0.001, lrf=0.01, momentum=0.9, weight_decay=0.0005,
warmup_epochs=3, warmup_bias_lr=0.0, close_mosaic=5
augmentation: mosaic=1.0, scale=0.5, translate=0.1, fliplr=0.5,
hsv_h=0.015, hsv_s=0.7, hsv_v=0.4
Training time: 28 minutes. Best epoch (validation): 20.

8. HOW TO REPRODUCE
  1. Open the notebook in Google Colab.
  2. Runtime > Change runtime type > T4 GPU.
  3. Runtime > Run all. The notebook downloads the data, trains, evaluates and saves results.

Real-time demo in Colab: paste colab_demo.py into a new cell and run it.

Live demo on a laptop:
  pip install ultralytics==8.4.242
  python live_demo.py drone_video.mp4     (or: python live_demo.py 0 for the webcam)

9. RESULTS ON THE TEST SET (shared classes)
                           Baseline (pretrained)  Fine-tuned  Change
Metric                                                              
Precision                                 0.2266      0.4963  0.2697
Recall                                    0.0733      0.3127  0.2394
mAP@0.5                                   0.0585      0.3044  0.2459
mAP@0.5:0.95                              0.0313      0.1719  0.1406
Inference time (ms)                       7.0368      6.2552 -0.7817
Total time per image (ms)                 9.7566      9.0055 -0.7512
FPS                                     102.4944    111.0436  8.5492
