# 🫁 Pneumonia Detection in Chest X-Rays using YOLOv11

This repository contains a high-stability deep learning pipeline designed to detect pneumonia in chest X-ray images. Utilizing the latest **YOLOv11s** architecture, the model is optimized for radiological imaging through specialized preprocessing and stable training configurations.

---

## 🚀 Key Features

- **Architecture:** YOLOv11s (Stable and lightweight for medical applications)
- **Dataset:** RSNA Pneumonia Detection Challenge (Processed)
- **Preprocessing:** Custom CLAHE (Contrast Limited Adaptive Histogram Equalization) for enhanced radiological feature visibility
- **Performance:** Achieved mAP50 of 0.555 and mAP50-95 of 0.221
- **Optimization:** AdamW optimizer with Cosine Learning Rate scheduling for stable convergence

---

## 🛠️ Technical Workflow

### 1. Data Preparation & Stratification
The pipeline performs a stratified split on positive pneumonia cases to ensure robust learning of bounding box features.

- Train/Val Split: 85% / 15%
- Focus: Positive samples for improved detection quality

---

### 2. Image Enhancement (Radiology Optimized)

Standard X-rays often suffer from low contrast. This project uses CLAHE-based enhancement:

```python
def apply_clahe(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(img)
```

---

### 3. Stable Training Configuration

To ensure robustness and prevent instability:

- Optimizer: AdamW (lr0 = 0.001)
- Image size: 640px
- Mosaic augmentation: disabled in final 10 epochs (close_mosaic=10)

---

## 📊 Results and Validation

The model demonstrates strong performance in detecting pneumonia-related opacities in chest X-rays.

| Metric        | Value |
|--------------|-------|
| Precision (P) | 0.566 |
| Recall (R)    | 0.594 |
| mAP50         | 0.555 |
| mAP50-95      | 0.221 |

---

### Sample Output
Successful detection with confidence score ~0.41

---

## 💻 Installation and Usage

### Requirements

```bash
pip install ultralytics opencv-python numpy pandas scikit-learn matplotlib tqdm
```

---

## 🏃 Quick Start

### 1. Prepare Dataset
Update `BASE_PATH` in the script to your RSNA dataset directory.

### 2. Train the Model
```bash
python train_pneumonia.py
```

### 3. Inference
```python
from ultralytics import YOLO

model = YOLO('best.pt')
model.predict('path_to_xray.png', conf=0.25)
```
