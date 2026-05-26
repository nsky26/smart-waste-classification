import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# -----------------------------
# Config
# -----------------------------
DATASET_DIR = "dataset"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "waste_classifier.h5")
LABELS_PATH = os.path.join(MODEL_DIR, "class_names.txt")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")
CHART_PATH = os.path.join("static", "charts", "accuracy_loss.png")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = int(os.getenv("EPOCHS", "12"))
VAL_SPLIT = float(os.getenv("VAL_SPLIT", "0.2"))
MAX_TRAIN_STEPS = int(os.getenv("MAX_TRAIN_STEPS", "0"))
MAX_VAL_STEPS = int(os.getenv("MAX_VAL_STEPS", "0"))


def create_data_generators():
    """
    Create train/validation data generators with augmentation.
    Dataset structure expected:
    dataset/
      train/plastic, paper, metal, glass, organic
      val/plastic, paper, metal, glass, organic
    """
    train_root = os.path.join(DATASET_DIR, "train")
    val_root = os.path.join(DATASET_DIR, "val")

    # If the val folder is empty, create a validation split from train automatically.
    has_images_in_val = False
    if os.path.isdir(val_root):
        for class_name in os.listdir(val_root):
            class_path = os.path.join(val_root, class_name)
            if os.path.isdir(class_path) and any(os.path.isfile(os.path.join(class_path, f)) for f in os.listdir(class_path)):
                has_images_in_val = True
                break

    if has_images_in_val:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=20,
            zoom_range=0.2,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            horizontal_flip=True,
            fill_mode="nearest",
        )
        val_datagen = ImageDataGenerator(rescale=1.0 / 255)

        train_generator = train_datagen.flow_from_directory(
            train_root,
            target_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
        )
        val_generator = val_datagen.flow_from_directory(
            val_root,
            target_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
        )
    else:
        print("Validation set is empty. Using validation_split from train folder.")
        split_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=20,
            zoom_range=0.2,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            horizontal_flip=True,
            fill_mode="nearest",
            validation_split=VAL_SPLIT,
        )

        train_generator = split_datagen.flow_from_directory(
            train_root,
            target_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            subset="training",
        )
        val_generator = split_datagen.flow_from_directory(
            train_root,
            target_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            subset="validation",
        )

    return train_generator, val_generator


def build_cnn_model(num_classes: int) -> tf.keras.Model:
    """Simple beginner-friendly CNN architecture."""
    model = models.Sequential(
        [
            layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_class_names(class_indices):
    # class_indices = {'glass':0,'metal':1,...}. We invert it for prediction output.
    ordered_classes = [class_name for class_name, _ in sorted(class_indices.items(), key=lambda x: x[1])]
    with open(LABELS_PATH, "w", encoding="utf-8") as file:
        for class_name in ordered_classes:
            file.write(f"{class_name}\n")


def plot_history(history):
    os.makedirs(os.path.dirname(CHART_PATH), exist_ok=True)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(CHART_PATH)
    print(f"Saved training chart at: {CHART_PATH}")


def save_metrics(history):
    metrics = {
        "accuracy": history.history["accuracy"],
        "val_accuracy": history.history["val_accuracy"],
        "loss": history.history["loss"],
        "val_loss": history.history["val_loss"],
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    # Optional CSV output using pandas.
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(os.path.join(MODEL_DIR, "training_metrics.csv"), index=False)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    train_generator, val_generator = create_data_generators()
    model = build_cnn_model(num_classes=train_generator.num_classes)
    model.summary()

    train_steps = MAX_TRAIN_STEPS if MAX_TRAIN_STEPS > 0 else None
    val_steps = MAX_VAL_STEPS if MAX_VAL_STEPS > 0 else None

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
    )

    model.save(MODEL_PATH)
    save_class_names(train_generator.class_indices)
    save_metrics(history)
    plot_history(history)

    print(f"Saved model at: {MODEL_PATH}")
    print(f"Saved class labels at: {LABELS_PATH}")


if __name__ == "__main__":
    main()
