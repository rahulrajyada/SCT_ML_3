import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==============================
# Image Size
# ==============================
IMG_SIZE = 64

# ==============================
# Dataset Paths
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(BASE_DIR, "dataset", "train")
TEST_PATH = os.path.join(BASE_DIR, "dataset", "test")

TRAIN_CATEGORIES = ["cats", "dogs"]
TEST_CATEGORIES = ["cats", "dogs"]   

# ==============================
# Load Dataset
# ==============================
def load_dataset(path, categories):

    X = []
    y = []

    for label, category in enumerate(categories):

        folder = os.path.join(path, category)

        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            continue

        print(f"Loading {category} images...")

        for image_name in os.listdir(folder):

            image_path = os.path.join(folder, image_name)

            try:

                image = cv2.imread(image_path)

                if image is None:
                    continue

                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                image = image / 255.0

                X.append(image.flatten())

                y.append(label)

            except Exception:
                continue

    return np.array(X), np.array(y)


# ==============================
# Load Data
# ==============================
print("Loading Training Dataset...")
X_train, y_train = load_dataset(TRAIN_PATH, TRAIN_CATEGORIES)

print("\nLoading Testing Dataset...")
X_test, y_test = load_dataset(TEST_PATH, TEST_CATEGORIES)

print("\nTraining Images :", len(X_train))
print("Testing Images  :", len(X_test))

# ==============================
# Train Model
# ==============================
print("\nTraining SVM Model...")

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

model.fit(X_train, y_train)

# ==============================
# Prediction
# ==============================
print("Predicting...")

y_pred = model.predict(X_test)

# ==============================
# Accuracy
# ==============================
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", accuracy)

print("\nClassification Report\n")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Cat", "Dog"]
))

print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, y_pred))

# ==============================
# Display Random Predictions
# ==============================

plt.figure(figsize=(12,8))

random_indices = random.sample(range(len(X_test)), min(6, len(X_test)))

for i, idx in enumerate(random_indices):

    plt.subplot(2,3,i+1)

    image = X_test[idx].reshape(IMG_SIZE, IMG_SIZE)

    plt.imshow(image, cmap="gray")

    actual = "Dog" if y_test[idx] == 1 else "Cat"
    predicted = "Dog" if y_pred[idx] == 1 else "Cat"

    color = "green" if actual == predicted else "red"

    plt.title(
        f"Actual : {actual}\nPredicted : {predicted}",
        color=color,
        fontsize=10
    )

    plt.axis("off")

plt.tight_layout()

plt.show()

# ==============================
# Display 3 Cats + 3 Dogs
# ==============================

plt.figure(figsize=(12,8))

count = 1

for label in [0,1]:

    shown = 0

    for i in range(len(X_test)):

        if y_test[i] == label:

            plt.subplot(2,3,count)

            image = X_test[i].reshape(IMG_SIZE,IMG_SIZE)

            plt.imshow(image,cmap="gray")

            actual = "Dog" if y_test[i] == 1 else "Cat"
            predicted = "Dog" if y_pred[i] == 1 else "Cat"

            color = "green" if actual == predicted else "red"

            plt.title(
                f"Actual : {actual}\nPredicted : {predicted}",
                color=color,
                fontsize=10
            )

            plt.axis("off")

            count += 1
            shown += 1

            if shown == 3:
                break

plt.tight_layout()

plt.show()