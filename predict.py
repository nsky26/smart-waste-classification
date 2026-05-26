import os
from typing import Dict, List

import numpy as np


DISPLAY_CLASS_NAMES = {
    "O": "Organic Waste",
    "R": "Recyclable Waste",
    "organic_waste": "Organic Waste",
    "recyclable_waste": "Recyclable Waste",
}


class WastePredictor:
    """Loads trained model and returns waste class prediction."""

    def __init__(self, model_path: str, labels_path: str):
        self.model_path = model_path
        self.labels_path = labels_path
        self.model = self._load_model()
        self.class_names = self._load_class_names()

    def _load_model(self):
        try:
            import tensorflow as tf  # Imported lazily to keep Flask startup resilient.
        except ImportError as error:
            raise ImportError(
                "TensorFlow is not installed. Install Python 3.10/3.11 and run: pip install -r requirements.txt"
            ) from error

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Train model first using train_model.py."
            )
        return tf.keras.models.load_model(self.model_path)

    def _load_class_names(self) -> List[str]:
        if not os.path.exists(self.labels_path):
            raise FileNotFoundError(
                f"Class labels not found at {self.labels_path}. Train model first."
            )
        with open(self.labels_path, "r", encoding="utf-8") as file:
            return [line.strip() for line in file.readlines() if line.strip()]

    def _display_class_name(self, class_name: str) -> str:
        return DISPLAY_CLASS_NAMES.get(class_name, class_name.replace("_", " ").title())

    def _prepare_image(self, image_path: str) -> np.ndarray:
        from tensorflow.keras.preprocessing import image

        # Resize to same size used during training.
        img = image.load_img(image_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0  # Keep normalization consistent.
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    def predict(self, image_path: str) -> Dict[str, object]:
        img_array = self._prepare_image(image_path)
        probs = self.model.predict(img_array, verbose=0)[0]
        predicted_index = int(np.argmax(probs))
        confidence = float(probs[predicted_index] * 100)

        return {
            "class_name": self._display_class_name(self.class_names[predicted_index]),
            "confidence": round(confidence, 2),
            "probabilities": {
                self._display_class_name(class_name): round(float(prob * 100), 2)
                for class_name, prob in zip(self.class_names, probs)
            },
        }
