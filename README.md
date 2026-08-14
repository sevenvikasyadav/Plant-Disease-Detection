# 🌿 LeafSight

**AI-powered plant disease detection using Fine-Tuned EfficientNetB0 and Grad-CAM Explainable AI.**

[![Live Demo](https://img.shields.io/badge/Live-Demo-326b45)](https://leafsight.onrender.com/)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-black)](https://flask.palletsprojects.com/)

---

## 🚀 Overview

**LeafSight** is a web-based plant disease detection system that uses a fine-tuned **EfficientNetB0** deep learning model to classify plant images into **27 disease and healthy-leaf classes**.

The project goes beyond simple classification by incorporating **Grad-CAM (Gradient-weighted Class Activation Mapping)** to visualize the regions of an image that contributed most strongly to the model's prediction.

The complete system is deployed as a web application with a **Flask backend** and an **HTML/CSS/JavaScript frontend**.

---

## ✨ Features

* 🌱 **27-class plant disease classification**
* 🧠 Fine-tuned **EfficientNetB0**
* 🎯 Prediction confidence score
* 🥇 Top-3 predictions
* 🔥 **Grad-CAM explainability**
* 🖼️ Drag-and-drop image upload
* 📱 Responsive web interface
* ⚡ Flask REST API
* 🌐 Production deployment
* 🔍 Visual model interpretation

---

## 🧠 Model

### Architecture

**EfficientNetB0**

```text
Input Image
224 × 224 × 3
       ↓
Data Augmentation
       ↓
EfficientNetB0
       ↓
Global Average Pooling
       ↓
Dropout
       ↓
Dense Layer
       ↓
27 Classes
```

The deployed model is the fine-tuned model trained for cross-dataset plant disease classification.

### Input

```text
224 × 224 × 3
```

### Output

```text
27 classes
```

The model contains its own EfficientNet preprocessing layers, so uploaded images are resized to `224 × 224` while preserving the `0–255` image range before being passed to the model.

---

# 📊 Dataset

LeafSight uses a combination of **PlantVillage** and **PlantDoc** data.

The final experiment was performed using **27 common classes** after removing a class with insufficient PlantDoc samples.

## PlantVillage

| Split      |     Images | Percentage |
| ---------- | ---------: | ---------: |
| Train      |     25,806 |        70% |
| Validation |      5,530 |        15% |
| Test       |      5,530 |        15% |
| **Total**  | **36,866** |   **100%** |

## PlantDoc

| Split      |    Images | Percentage |
| ---------- | --------: | ---------: |
| Train      |     2,043 |     69.97% |
| Validation |       438 |     15.00% |
| Test       |       439 |     15.03% |
| **Total**  | **2,920** |   **100%** |

Every split contains all 27 classes.

---

# 📈 Model Performance

A major objective of the project was to investigate the **domain shift** between PlantVillage and PlantDoc.

## Overall Results

| Evaluation                  |   Accuracy | Top-3 Accuracy |
| --------------------------- | ---------: | -------------: |
| PlantVillage Test           | **98.48%** |     **99.93%** |
| PlantDoc Before Fine-Tuning |     26.42% |         53.53% |
| PlantDoc After Fine-Tuning  | **54.21%** |     **78.36%** |

The results demonstrate a substantial improvement on PlantDoc after fine-tuning.

---

## PlantDoc — Before Fine-Tuning

| Metric          |  Score |
| --------------- | -----: |
| Accuracy        | 26.42% |
| Macro Precision | 37.82% |
| Macro Recall    | 24.56% |
| Macro F1        | 22.71% |
| Weighted F1     | 25.94% |

---

## PlantDoc — After Fine-Tuning

| Metric          |      Score |
| --------------- | ---------: |
| Accuracy        | **54.21%** |
| Macro Precision | **49.97%** |
| Macro Recall    | **48.83%** |
| Macro F1        | **48.65%** |
| Weighted F1     | **52.89%** |

---

## 🔬 Domain Shift

The large difference between PlantVillage and PlantDoc performance is an important observation.

PlantVillage images are generally more controlled, while PlantDoc contains more varied real-world conditions such as:

* Different backgrounds
* Different lighting
* Different camera angles
* Complex surroundings
* Natural variations in leaves
* Different image quality

The model achieved **98.48% accuracy on PlantVillage**, but only **26.42% before fine-tuning on PlantDoc**.

After fine-tuning, PlantDoc accuracy increased to **54.21%**.

This demonstrates both the challenge of real-world generalization and the value of fine-tuning on data from the target domain.

---

# 🔥 Explainable AI — Grad-CAM

LeafSight uses **Grad-CAM** to provide a visual explanation of the model's prediction.

Instead of only returning:

```text
Prediction: Tomato — Late blight
Confidence: 87.42%
```

the application also generates a heatmap showing the regions that contributed most strongly to the prediction.

### Interpretation

* 🔴 Warmer regions indicate stronger contribution.
* 🟢 Intermediate regions indicate moderate contribution.
* 🔵 Cooler regions indicate relatively lower contribution.

Grad-CAM helps investigate whether the model is focusing on meaningful leaf characteristics rather than irrelevant parts of the image.

---

# 🖥️ Application

## Upload

![LeafSight Home](screenshots/home.png)

## Prediction

![LeafSight Prediction](screenshots/prediction.png)

## Grad-CAM

![LeafSight Grad-CAM](screenshots/gradcam.png)

---

# 🏗️ System Architecture

```text
                    User
                     │
                     ▼
             Upload Plant Image
                     │
                     ▼
          HTML / CSS / JavaScript
                     │
                     ▼
                Flask API
                     │
                     ▼
            Image Preprocessing
             224 × 224 × 3
                     │
                     ▼
             Fine-Tuned
             EfficientNetB0
                     │
             ┌───────┴────────┐
             ▼                ▼
       Classification       Grad-CAM
             │                │
             ▼                ▼
       Top Predictions      Heatmap
             │                │
             └───────┬────────┘
                     ▼
               JSON Response
                     │
                     ▼
                 Frontend
                     │
                     ▼
             Results + Heatmap
```

---

# 🛠️ Technology Stack

## Machine Learning

* Python
* TensorFlow
* Keras
* EfficientNetB0
* NumPy
* OpenCV
* Grad-CAM

## Backend

* Flask
* Gunicorn

## Frontend

* HTML5
* CSS3
* JavaScript

## Deployment

* Render

---

# 📁 Project Structure

```text
LeafSight/
│
├── model/
│   ├── EfficientNetB0_PlantDoc_finetuned_best.keras
│   └── classes.json
│
├── screenshots/
│   ├── home.png
│   ├── prediction.png
│   └── gradcam.png
│
├── static/
│   ├── script.js
│   └── style.css
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
├── .python-version
├── .gitignore
├── LICENSE
└── README.md
```

---

# ⚙️ Run Locally

## 1. Clone the repository

```bash
git clone <GITHUB_REPOSITORY_URL>
cd LeafSight
```

## 2. Create a virtual environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Run the application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

# 🌐 Deployment

LeafSight is deployed as a production Flask application.

The production server uses:

```bash
gunicorn app:app
```

### Live Application

[**Open LeafSight →**](https://leafsight.onrender.com/)

---

# ⚠️ Limitations

LeafSight is an experimental AI-based classification system.

The model's prediction should **not be considered a professional agricultural diagnosis**.

Performance may vary significantly for images that differ from the training data.

In particular, the difference between PlantVillage and PlantDoc performance demonstrates that domain shift remains a significant challenge.

---

# 🔮 Future Improvements

* Expand the number of plant disease classes
* Improve generalization to real-world images
* Incorporate additional datasets
* Add disease descriptions and prevention information
* Add treatment recommendations from verified agricultural sources
* Improve uncertainty estimation
* Explore stronger computer vision architectures
* Improve Grad-CAM visualization
* Add multilingual support
* Add batch image analysis
* Add model comparison experiments

---

# 📜 License

This project is licensed under the MIT License.

See [`LICENSE`](LICENSE) for details.

---

## ⚠️ Disclaimer

LeafSight is intended for **educational and research purposes**.

Predictions generated by the system should not replace advice from qualified agricultural professionals.

---

## 🌿 Project

**LeafSight — AI-powered plant disease detection with explainable deep learning.**
