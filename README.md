
# Hard Hat Detector — Workers With/Without Helmet (YOLOv8)

This project detects construction workers **with** and **without** helmets using a YOLOv8 model trained on the [Hard Hat Detection dataset](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection). It extends YOLO detections with a logic that associates `helmet` and `head` bounding boxes to classify safety states:

* **Worker with hard hat** = detected person/head matched with a helmet.
* **Worker without hard hat** = detected person/head without a helmet.

## Features

* YOLOv8 object detection (Ultralytics).
* Custom post-processing with IoU and bounding-box expansion to associate heads and helmets.
* **Gradio Web App** for interactive demo in Google Colab or locally.
* Configurable confidence/IoU thresholds.
* GPU/CPU auto-detection.

## Project Structure

```
hardhat-detector/
├─ README.md
├─ requirements.txt
├─ data/
│  └─ data_hh.yaml        # Dataset config
├─ weights/
│  └─ best.pt             # Trained YOLOv8 weights (use Git LFS or Releases)
└─ notebooks/
   └─ main.ipynb   # Colab notebook for training and experiments
```

## Installation

Clone and install dependencies:

```bash
git clone https://github.com/ahmaddkheir/hardhat-detector.git
cd HARD HAT DETECTION
pip install -r requirements.txt
```

> **Torch:** Install the correct version from [PyTorch.org](https://pytorch.org/) depending on your system (CPU or CUDA GPU). On Colab, Ultralytics auto-installs a compatible version.

## Training

Example YOLOv8 training run:

```bash
yolo detect train \
  data=data/data_hh.yaml \
  model=yolov8s.pt \
  imgsz=640 \
  epochs=50 \
  batch=16 \
  project=runs/train \
  name=hardhat_yolov8s
```

Training outputs (metrics, plots, results) will be stored in `runs/train/`.

## Inference

Run detection on images or video:

```bash
yolo detect predict \
  model=weights/best.pt \
  source=path/to/images_or_video \
  conf=0.25 \
  save=True
```


## Dataset Notes

The original dataset contains `helmet`, `head`, and `person`. This project merges them into two higher-level classes using **IoU overlap** and **bounding-box inflation**:

* If a helmet overlaps a head/person, mark **with hard hat**.
* If a head is unmatched, mark **without hard hat**.

## Deployment

Google Colab (Recommended):
This project is designed to run smoothly on Google Colab. The training notebook and Gradio demo are ready to launch without any additional setup — all dependencies are pre-installed or handled automatically.
Simply open the provided notebook under notebooks/HardHat_Training.ipynb, run all cells, and the Gradio app will start in Colab.

Local (Optional):
Running locally requires setting up Python 3.10+, PyTorch (matching your system’s CUDA/CPU), Ultralytics, Gradio, OpenCV, and other dependencies listed in requirements.txt. Because of the heavy environment requirements, this can be more complex than Colab.
