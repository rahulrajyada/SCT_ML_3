# 🐱🐶 Cats vs Dogs Image Classification using SVM

This project is part of my **Machine Learning Internship** at **SkillCraft Technology**.

The objective of this project is to classify images of **Cats** and **Dogs** using a **Support Vector Machine (SVM)** classifier from Scikit-learn.

---

## 📌 Project Overview

This project demonstrates the complete machine learning workflow for image classification:

- Loading image datasets
- Image preprocessing
- Feature extraction
- Training an SVM classifier
- Predicting image classes
- Evaluating model performance
- Displaying prediction results

---

## 📂 Project Structure

```
SCT_ML_3/
│
├── dataset/
│   ├── train/
│   │   ├── cats/
│   │   └── dogs/
│   │
│   └── test/
│       ├── cats/
│       └── dogs/
│
├── cats_dogs_svm.py
├── requirements.txt
└── README.md
```

---

## 🛠 Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## 📊 Dataset

Dataset used:

**Dogs vs Cats Dataset (Kaggle)**

https://www.kaggle.com/c/dogs-vs-cats/data

For this project, a small subset of the dataset was used for training and testing.

---

## ⚙ Features

- Image preprocessing using OpenCV
- Resize images to 64 × 64 pixels
- Convert images to grayscale
- Flatten image pixels into feature vectors
- Train Support Vector Machine (SVM)
- Predict image classes
- Generate Classification Report
- Generate Confusion Matrix
- Display Actual vs Predicted images

---

## ▶ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/rahulrajyada/SCT_ML_3.git
```

### 2. Open the project folder

```bash
cd SCT_ML_3
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python cats_dogs_svm.py
```

---

## 📈 Sample Output

The program displays:

- Model Accuracy
- Classification Report
- Confusion Matrix
- Sample Predictions

Example:

```
Accuracy: 60.14%

Classification Report

             precision    recall    f1-score

Cat            0.60        0.62       0.61
Dog            0.61        0.58       0.59
```

---

## 📷 Prediction Visualization

The application displays sample test images with:

- Actual Class
- Predicted Class
- Correct predictions shown in Green
- Incorrect predictions shown in Red

---

## 📚 Concepts Used

- Image Processing
- Computer Vision
- Supervised Machine Learning
- Binary Classification
- Support Vector Machine (SVM)
- Feature Extraction
- Model Evaluation

---

## 🚀 Future Improvements

- Increase dataset size
- Use HOG feature extraction
- Hyperparameter tuning
- Implement CNN using TensorFlow/Keras
- Improve classification accuracy

---

## 👨‍💻 Author

**Rahul Raj Yadav**

Machine Learning Intern at SkillCraft Technology

GitHub:
https://github.com/rahulrajyada

LinkedIn:
https://www.linkedin.com/in/rahulrajyada/

---

## ⭐ Acknowledgements

- SkillCraft Technology
- Kaggle
- Scikit-learn Documentation
- OpenCV Documentation