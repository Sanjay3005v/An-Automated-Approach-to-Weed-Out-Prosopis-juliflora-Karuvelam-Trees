# An Automated Approach to Weed Out *Prosopis juliflora* (Karuvelam Trees)

A Gradio-based web application for detecting *Prosopis juliflora* (Karuvelam) trees in images using a PyTorch Faster R-CNN (`fasterrcnn_resnet50_fpn`) object detection model.

## Overview

When launched, `app.py`:

1. Downloads pre-trained model weights (`karuvelam_model_weights.pth`) from Google Drive via `gdown`.
2. Builds a `fasterrcnn_resnet50_fpn` model (`FasterRCNN_ResNet50_FPN_Weights.DEFAULT`) with a `FastRCNNPredictor` head configured for `num_classes = 2`, loads the saved state dictionary onto CPU, and sets the model to evaluation mode.
3. Resizes and normalizes uploaded images (`640x640`, ImageNet mean/std normalization) and runs inference with `torch.no_grad()`.
4. Draws bounding boxes and confidence scores for detections with `score > 0.5` on the output image.
5. Serves an interactive Gradio interface titled **"Karuvelam Tree Detector"** taking an image input and returning the annotated image.

## Tech Stack & Dependencies

- **Language:** Python
- **Dependencies** (from `requirements.txt`):
  - `torch`
  - `torchvision`
  - `numpy`
  - `gradio`
  - `Pillow`
  - `gdown`

> **Note:** `predict()` in `app.py` also calls `cv2.rectangle` and `cv2.putText` (OpenCV), though `cv2` is not imported in `app.py` and `opencv-python` is not listed in `requirements.txt`.

## Project Structure

```text
.
├── app.py              # Model download/loading, inference pipeline, and Gradio UI
└── requirements.txt    # Python package dependencies
```

## Setup & Usage

1. Install the listed Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the Gradio application:

   ```bash
   python app.py
   ```
