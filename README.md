# romi_robot_computer_vision
This is a code base for object detection via computer vision using opencv and python for the romi robot platform
# Real-Time Object Orientation Detection using Hybrid Classical Computer Vision

## Overview

This project implements a real-time object orientation detection system using classical computer vision techniques in Python and OpenCV.

The system captures frames from a webcam, segments the dominant object using a hybrid segmentation pipeline, extracts contours, estimates orientation using multiple methods, and displays the object angle in real time.

---

## Features

* Real-time webcam input
* Hybrid segmentation using:

  * Otsu Thresholding
  * Canny Edge Detection
  * Saliency Detection
* Majority voting-based mask fusion
* Morphological refinement
* Contour filtering
* Orientation estimation using:

  * Rotated Bounding Rectangle (`minAreaRect`)
  * Principal Component Analysis (PCA)
* Confidence estimation
* Real-time visualization
* FPS counter

---

## Pipeline

```text
Webcam Input
    ↓
Frame Acquisition
    ↓
Preprocessing
(Grayscale + Gaussian Blur)
    ↓
Hybrid Segmentation
 ├── Otsu Thresholding
 ├── Canny Edge Detection
 └── Saliency Detection
    ↓
Voting-Based Fusion
(2 out of 3 agreement)
    ↓
Morphological Closing
    ↓
Contour Detection
    ↓
Contour Filtering
 ├── Area Filtering
 └── Aspect Ratio Filtering
    ↓
Largest Contour Selection
    ↓
Orientation Estimation
 ├── minAreaRect
 └── PCA
    ↓
Confidence Estimation
    ↓
Final Visualization
```

---

## Requirements

* Python 3.9+
* OpenCV
* NumPy
* Conda (recommended)

---

## Environment Setup

This project was developed inside a Conda environment named:

```bash
romi
```

### Activate Environment

```bash
conda activate romi
```

---

## Install Dependencies

Install required libraries:

```bash
pip install opencv-contrib-python numpy
```

or using conda:

```bash
conda install numpy
pip install opencv-contrib-python
```

---

## Important Note

This project uses OpenCV Saliency API:

```python
cv.saliency.StaticSaliencySpectralResidual_create()
```

So you **must install**:

```bash
opencv-contrib-python
```

Regular `opencv-python` will not work.

---

## Project Structure

```text
project/
│
├── main.py
├── README.md
```

---

## How to Run

Navigate to project folder:

```bash
cd path/to/project
```

Run:

```bash
python main.py
```

---

## Controls

* Press **Q** to quit application

---

## Output Display

The application shows:

### Detection Window

* Rotated bounding box
* Orientation axis
* Center point
* Angle text
* Confidence score
* FPS counter

### Mask Window

* Final segmentation mask

### Original Window

* Original webcam feed

---

## Current Limitations

* Sensitive to cluttered backgrounds
* Works best with a dominant foreground object
* Performance may degrade in poor lighting
* Multiple overlapping objects may affect detection

---

## Future Improvements

* Multi-object detection
* Better segmentation methods
* Deep learning integration (YOLO)
* Improved robustness in complex scenes
* Video input support

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Classical Computer Vision

---

## Author

Sidharth Shibu
