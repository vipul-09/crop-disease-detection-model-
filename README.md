# 🌱 Multi-Crop Disease Detection System

An AI-powered Multi-Crop Disease Detection System that identifies plant diseases from leaf images, localizes infected regions, estimates disease severity, and provides crop-specific treatment recommendations using Deep Learning and Computer Vision techniques.

---

## 📌 Overview

Plant diseases can significantly reduce crop yield and quality. This project leverages Deep Learning and Image Processing to automatically detect diseases in crop leaves, estimate the severity of infection, and suggest appropriate treatment measures.

The system supports:

- Disease Identification
- Disease Localization (Infected Area Detection)
- Severity Estimation
- Severity Percentage Calculation
- Treatment Recommendations
- Model Performance Evaluation

---

## 🚀 Features

### 1. Disease Detection
Classifies crop leaf images into multiple disease categories and healthy classes.

### 2. Disease Localization
Highlights and outlines infected regions on leaf images using Computer Vision techniques.

### 3. Severity Analysis
Calculates the severity of infection based on the affected leaf area.

Severity Levels:
- Low
- Medium
- High

### 4. Severity Percentage
Provides a numerical estimate of infection severity.

Example:
```text
Disease: Tomato Late Blight
Severity Level: Medium
Severity Percentage: 18.7%
```

### 5. Treatment Recommendation
Generates disease-specific recommendations and preventive measures.

---

## 🛠️ Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- Scikit-Learn
- Matplotlib
- PIL

---

## 🧠 Model Architecture

The disease classification module uses a Convolutional Neural Network (CNN) based on a pretrained ResNet architecture.

```text
Input Image
      │
      ▼
Image Preprocessing
      │
      ▼
ResNet-Based Classifier
      │
      ├── Disease Prediction
      ├── Localization
      ├── Severity Estimation
      └── Recommendation Engine
```

---

## 📂 Project Structure

```text
Multi-Crop-Disease-Detection/
│
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   └── trained_model.pth
│
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── localization.py
│   ├── severity.py
│   └── recommendation.py
│
├── notebooks/
│   └── training.ipynb
│
├── results/
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   └── sample_predictions/
│
├── requirements.txt
│
├── README.md
│
└── LICENSE
```

---

## 📊 Model Evaluation

The model is evaluated using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

### Example Metrics

| Metric | Score |
|----------|----------|
| Accuracy | 95.2% |
| Precision | 94.8% |
| Recall | 94.5% |
| F1-Score | 94.6% |

> Replace these values with your actual experimental results.

---

## 📈 Confusion Matrix

The confusion matrix provides a visual representation of model predictions across all disease classes.

Example:

```python
from sklearn.metrics import confusion_matrix
```

Output is saved in:

```text
results/confusion_matrix.png
```

---

## 📄 Classification Report

The classification report includes:

- Precision
- Recall
- F1-Score
- Support

Generated using:

```python
from sklearn.metrics import classification_report
```

Output is saved in:

```text
results/classification_report.txt
```

---

## 🔬 Severity Estimation

Severity is calculated as:

```text
Severity (%) =
(Infected Pixels / Total Leaf Pixels) × 100
```

Severity Levels:

| Severity Percentage | Level |
|---------------------|--------|
| 0–10% | Low |
| 10–30% | Medium |
| >30% | High |

---

## 💡 Sample Output

```text
Disease Detected: Tomato Late Blight

Severity Level: Medium

Severity Percentage: 18.7%

Recommendation:
Apply copper-based fungicide and remove infected leaves.
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Multi-Crop-Disease-Detection.git
```

Navigate to project directory:

```bash
cd Multi-Crop-Disease-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Training

```bash
python src/train.py
```

---

## 🔍 Run Prediction

```bash
python src/predict.py
```

---

## 🌾 Supported Crops

Examples:

- Tomato
- Potato
- Corn
- Pepper
- Apple

Additional crops can be added by training on new datasets.

---

## 🔮 Future Improvements

- YOLOv8-based disease localization
- ConvNeXt-based classification
- Explainable AI using SHAP
- Grad-CAM visualization
- Streamlit Web Application
- Mobile Deployment
- Real-time Camera Detection

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Open a Pull Request

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Vipul Kumar Verma**

B.Tech CSE (AI & ML)  
VIT Bhopal University

### Connect with Me

- GitHub: https://github.com/your-username
- LinkedIn: https://linkedin.com/in/your-profile

---

⭐ If you found this project useful, consider giving it a star.
