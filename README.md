# 🏥 Multi-Modal ICU Anomaly Detection

A deep learning-based healthcare monitoring system that leverages **computer vision** and **temporal sequence modeling** to detect anomalous patient activity in Intensive Care Units (ICUs). The framework combines CNN-based spatial feature extraction with LSTM-based temporal analysis to identify critical events and support real-time patient monitoring.

---

## 📌 Overview

Continuous patient monitoring in ICUs generates large volumes of visual and physiological data, making manual observation challenging. This project proposes a **Multi-Modal Anomaly Detection Framework** that analyzes patient video streams and temporal patterns to automatically detect abnormal conditions and potential deterioration events.

The system utilizes:

- **CNNs** for spatial feature extraction from video frames
- **LSTMs** for learning temporal dependencies
- **Transfer Learning** using ResNet-50
- **OpenCV-based preprocessing pipelines**
- **Class imbalance handling** for improved clinical recall

---

## ✨ Features

- Real-time ICU anomaly detection
- CNN + LSTM fusion architecture
- Automated video preprocessing and feature extraction
- Transfer learning with ResNet-50 backbone
- Temporal sequence modeling for patient activity analysis
- Scalable training and inference pipeline
- Performance evaluation using standard classification metrics

---

## 🏗️ System Architecture

```text
Input ICU Video
        │
        ▼
 Frame Extraction
        │
        ▼
   ResNet-50 CNN
(Spatial Features)
        │
        ▼
 Temporal Sequences
        │
        ▼
      LSTM
(Temporal Learning)
        │
        ▼
 Fully Connected Layer
        │
        ▼
 Normal / Anomalous Event
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|-----------|-------------|
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Programming Language | Python |

---

## 📂 Project Structure

```text
Anomaly-Detection/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── models/
│   ├── cnn_model.py
│   ├── lstm_model.py
│   └── fusion_model.py
│
├── preprocessing/
│   ├── frame_extraction.py
│   └── data_loader.py
│
├── notebooks/
│
├── results/
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/WaseemUllah655/Anomaly-Detection.git
cd Anomaly-Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Train the Model

```bash
python train.py
```

### Run Inference

```bash
python predict.py
```

---

## 📊 Model Pipeline

1. Extract frames from ICU video streams
2. Preprocess and normalize image data
3. Generate spatial embeddings using ResNet-50
4. Create temporal sequences from extracted features
5. Train LSTM network on sequential representations
6. Perform anomaly classification
7. Generate alerts for detected anomalies

---

## 📈 Evaluation Metrics

The model can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

```text
Accuracy    : XX%
Precision   : XX%
Recall      : XX%
F1-Score    : XX%
```

Replace the above values with your experimental results.

---

## 🔬 Future Improvements

- Multi-modal fusion with physiological sensor data
- Real-time deployment on edge devices
- Attention-based sequence modeling
- Transformer architectures for temporal learning
- ICU alert prioritization system
- Explainable AI for clinical interpretation

---

## 👨‍💻 Author

**Payal Singh**

AI/ML Engineer | Deep Learning | Computer Vision | Healthcare AI

LinkedIn: https://linkedin.com/in/your-profile

---

## 📜 License

This project is intended for research and educational purposes.

MIT License