import os
import joblib
import numpy as np

CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]

FEATURE_NAMES = ["Sepal length", "Sepal width", "Petal length", "Petal width"]
TRAINING_MIN = np.array([4.3, 2.0, 1.0, 0.1])
TRAINING_MAX = np.array([7.9, 4.4, 6.9, 2.5])
RANGE_MARGIN = 0.1
ALLOWED_MIN = np.maximum(TRAINING_MIN - RANGE_MARGIN * (TRAINING_MAX - TRAINING_MIN), 0.0)
ALLOWED_MAX = TRAINING_MAX + RANGE_MARGIN * (TRAINING_MAX - TRAINING_MIN)


def get_model_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(current_dir, "..", "model.joblib"),
        os.path.join(current_dir, "model.joblib"),
        "model.joblib",
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(
        "Could not locate 'model.joblib'. Please ensure the model was trained "
        "and saved in the project root directory."
    )


MODEL_PATH = get_model_path()
model = joblib.load(MODEL_PATH)


def check_input_range(features_array):
    outside = (features_array < ALLOWED_MIN) | (features_array > ALLOWED_MAX)
    if outside.any():
        problems = [
            f"{FEATURE_NAMES[i]} must be between {ALLOWED_MIN[i]:.2f} and {ALLOWED_MAX[i]:.2f} cm"
            for i in np.where(outside.any(axis=0))[0]
        ]
        raise ValueError(
            "These measurements are outside the range the model was trained on, "
            "so the prediction would not be reliable: " + "; ".join(problems) + "."
        )


def predict(features):
    features_array = np.array(features, dtype=float)
    if features_array.ndim == 1:
        features_array = features_array.reshape(1, -1)

    check_input_range(features_array)

    predicted_class_index = int(model.predict(features_array)[0])
    return CLASS_NAMES[predicted_class_index]


if __name__ == "__main__":
    test_sample = [5.1, 3.5, 1.4, 0.2]
    result = predict(test_sample)
    print(f"Loaded model from: {MODEL_PATH}")
    print(f"Test input: {test_sample}")
    print(f"Predicted species: {result}")
