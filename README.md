# Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model

AI 375 Computer Vision, Assignment 2, by Muhammad Mohib Bhatti.

YOLOv8n pretrained on COCO (the baseline) is compared with the same model fine-tuned on the [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) drone dataset, at the same image size (640) and on the same test images.

## Results on the test set

1,610 images, scored on the 6 classes that both models share, on a Google Colab Tesla T4.

| Metric | Baseline | Fine-tuned |
| --- | --- | --- |
| Precision | 0.227 | 0.496 |
| Recall | 0.073 | 0.313 |
| mAP@0.5 | 0.059 | 0.304 |
| mAP@0.5:0.95 | 0.031 | 0.172 |
| Inference time (ms) | 7.0 | 6.3 |
| FPS | 102 | 111 |

![Baseline and fine-tuned results](results/figures/comparison.png)

## What is in this repository

| Path | Content |
| --- | --- |
| `AI375_A2_YOLOv8_VisDrone.ipynb` | Complete code with all outputs, run on Google Colab |
| `weights/best.pt` | Fine-tuned model (10 VisDrone classes) |
| `training/` | Training settings, log of every epoch, dataset file |
| `results/` | Tables, graphs and sample detections |
| `colab_demo.py` | Real-time video demo, run as a Colab cell |
| `live_demo.py` | Live demo on a laptop (webcam or video file) |
| `README.txt` | Dataset, preprocessing, environment, random seed, how to reproduce |
| `requirements.txt` | Library versions |

## Run the demo

In Google Colab, paste `colab_demo.py` into a new cell and run it.

On a laptop:

```
pip install ultralytics==8.4.242
python live_demo.py drone.mp4      # or: python live_demo.py 0  (webcam)
```
