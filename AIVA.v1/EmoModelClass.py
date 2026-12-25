"""
EmoModelClass.py

Inference wrapper for the AIVA / ARIAA emotion classifier.

This wrapper reconstructs the interface used in the original notebook:

    from EmoModelClass import EmoModelWrapper
    model = EmoModelWrapper(
        "emoModel.keras",
        "tokenizer.joblib",
        "label_encoder.joblib",
        100
    )
    predictions = model.predict(["I'm fine", "I am excited about today"])

Expected training pipeline:
- Keras Tokenizer(num_words=10000, oov_token="<OOV>")
- pad_sequences(maxlen=100, padding="post", truncating="post")
- LabelEncoder fitted on the training labels
- Keras model outputting softmax probabilities

Install runtime dependencies with:
    pip install tensorflow joblib numpy

The model and both .joblib artifacts must be present at the paths supplied
to the constructor. This file does not contain or recreate trained weights.
"""

from pathlib import Path
from typing import Iterable, Union

import joblib
import numpy as np
import tensorflow as tf
from keras.utils import pad_sequences


TextInput = Union[str, Iterable[str]]


class EmoModelWrapper:
    """Load the trained emotion model and expose simple prediction methods."""

    def __init__(
        self,
        model_path: Union[str, Path],
        tokenizer_path: Union[str, Path],
        label_encoder_path: Union[str, Path],
        max_length: int = 100,
    ):
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer.")

        self.model_path = Path(model_path).expanduser()
        self.tokenizer_path = Path(tokenizer_path).expanduser()
        self.label_encoder_path = Path(label_encoder_path).expanduser()
        self.max_length = max_length

        missing = [
            str(path)
            for path in (
                self.model_path,
                self.tokenizer_path,
                self.label_encoder_path,
            )
            if not path.is_file()
        ]
        if missing:
            missing_list = "\n  - ".join(missing)
            raise FileNotFoundError(
                "Required emotion-model artifact(s) were not found:\n"
                f"  - {missing_list}\n"
                "Train/recover the model and save all three artifacts before "
                "initializing EmoModelWrapper."
            )

        self.model = tf.keras.models.load_model(self.model_path)
        self.tokenizer = joblib.load(self.tokenizer_path)
        self.label_encoder = joblib.load(self.label_encoder_path)

        if not hasattr(self.tokenizer, "texts_to_sequences"):
            raise TypeError(
                "tokenizer_path must contain a compatible Keras Tokenizer."
            )
        if not hasattr(self.label_encoder, "inverse_transform"):
            raise TypeError(
                "label_encoder_path must contain a fitted label encoder."
            )

        output_shape = self.model.output_shape
        if isinstance(output_shape, list):
            raise ValueError("This wrapper expects a model with one output.")
        if output_shape[-1] != len(self.label_encoder.classes_):
            raise ValueError(
                "Model output count does not match the number of labels: "
                f"{output_shape[-1]} outputs vs "
                f"{len(self.label_encoder.classes_)} labels."
            )

    @staticmethod
    def _normalize_inputs(texts: TextInput):
        """Normalize one string or an iterable of strings into a list."""
        if isinstance(texts, str):
            normalized = [texts]
        else:
            try:
                normalized = list(texts)
            except TypeError as exc:
                raise TypeError(
                    "Input must be a string or an iterable of strings."
                ) from exc

        if not normalized:
            raise ValueError("At least one text input is required.")

        if any(not isinstance(item, str) for item in normalized):
            raise TypeError("Every input item must be a string.")

        return [item.strip() for item in normalized]

    def _prepare(self, texts: TextInput):
        normalized = self._normalize_inputs(texts)
        sequences = self.tokenizer.texts_to_sequences(normalized)
        padded = pad_sequences(
            sequences,
            maxlen=self.max_length,
            padding="post",
            truncating="post",
        )
        return normalized, padded

    def predict_proba(self, texts: TextInput):
        """Return one softmax probability vector per input text."""
        _, padded = self._prepare(texts)
        probabilities = self.model.predict(padded, verbose=0)
        probabilities = np.asarray(probabilities)

        if probabilities.ndim != 2:
            raise ValueError(
                "Expected the model to return a 2D array of class probabilities."
            )
        return probabilities

    def predict(self, texts: TextInput):
        """
        Return predicted emotion labels as a NumPy array of strings.

        A single string returns an array with one element, matching the
        original notebook's observed behavior.
        """
        probabilities = self.predict_proba(texts)
        class_indices = np.argmax(probabilities, axis=1)
        return self.label_encoder.inverse_transform(class_indices)

    def predict_details(self, texts: TextInput):
        """
        Return label, confidence, and all class probabilities for each input.

        Confidence is the model's maximum softmax score, not a guarantee that
        the prediction is correct or well-calibrated.
        """
        probabilities = self.predict_proba(texts)
        class_indices = np.argmax(probabilities, axis=1)
        labels = self.label_encoder.inverse_transform(class_indices)
        classes = self.label_encoder.classes_

        results = []
        for label, row in zip(labels, probabilities):
            results.append(
                {
                    "emotion": str(label),
                    "confidence": float(np.max(row)),
                    "probabilities": {
                        str(class_name): float(score)
                        for class_name, score in zip(classes, row)
                    },
                }
            )
        return results
