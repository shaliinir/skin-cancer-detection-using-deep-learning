
import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1. CONFIGURATION
# =====================================

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "validation")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================
# 2. LOAD DATASET
# =====================================

train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

val_data = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_data.class_names
num_classes = len(class_names)

print("Classes:", class_names)
print("Number of classes:", num_classes)

if num_classes != 7:
    raise ValueError("Expected seven HAM10000 classes.")

if val_data.class_names != class_names:
    raise ValueError("Training and validation classes do not match.")

# Save class names for prediction later
with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f)

# =====================================
# 3. CLASS WEIGHTS
# =====================================

class_counts = []

for class_name in class_names:
    folder = os.path.join(TRAIN_DIR, class_name)

    count = sum(
        1 for file in os.listdir(folder)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    class_counts.append(count)

if any(count == 0 for count in class_counts):
    raise ValueError("At least one training class is empty.")

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=np.repeat(
        np.arange(num_classes),
        class_counts
    )
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(class_weights_array)
}

print("Class weights:", class_weights)

# =====================================
# 4. DATA AUGMENTATION
# =====================================

augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

# =====================================
# 5. LOAD MOBILENETV2
# =====================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

# =====================================
# 6. BUILD MODEL
# =====================================

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = augmentation(inputs)

# MobileNetV2 preprocessing: [0,255] to [-1,1]
x = layers.Rescaling(
    scale=1./127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

x = layers.Dense(128, activation="relu")(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# =====================================
# 7. COMPILE MODEL
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 8. CALLBACKS
# =====================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(
            MODEL_DIR,
            "skin_cancer_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-7
    )
]

# =====================================
# 9. OPTIMIZE DATA PIPELINE
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
val_data = val_data.prefetch(AUTOTUNE)

# =====================================
# 10. TRAIN MODEL
# =====================================

print("\nStarting model training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# 11. PLOT ACCURACY
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig(
    os.path.join(MODEL_DIR, "accuracy.png")
)

plt.show()

# =====================================
# 12. PLOT LOSS
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig(
    os.path.join(MODEL_DIR, "loss.png")
)

plt.show()

print("\nTraining completed successfully!")
print("Model saved inside models folder.")
