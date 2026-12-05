
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load trained model
model = tf.keras.models.load_model(
    "models/skin_cancer_model.keras"
)

# Load class names
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

print("Classes:", class_names)

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Get true labels
y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_dataset
])

# Get predictions
predictions = model.predict(test_dataset)
y_pred = np.argmax(predictions, axis=1)

# Accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=range(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("HAM10000 Test Confusion Matrix")
plt.tight_layout()

plt.savefig("models/confusion_matrix.png")
plt.show()

print("\nEvaluation completed successfully!")
print("Confusion matrix saved in models folder.")
