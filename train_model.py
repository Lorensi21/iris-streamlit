import os
import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


def main():
    print("=" * 70)
    print("  PRACTICAL TASK: TRAIN, EVALUATE, AND SAVE YOUR FIRST ML MODEL")
    print("=" * 70)

    # Step 1
    print("\n" + "-" * 70)
    print("STEP 1: Load and Explore the Dataset")
    print("-" * 70)

    iris = load_iris()
    X = iris.data
    y = iris.target

    n_samples, n_features = X.shape
    feature_names = [str(f) for f in iris.feature_names]
    target_names = [str(t) for t in iris.target_names]

    print(f"* Number of samples: {n_samples}")
    print(f"* Number of features: {n_features}")
    print(f"* Feature names:     {feature_names}")
    print(f"* Target/Class names:{target_names}")


    # Step 2
    print("\n" + "-" * 70)
    print("STEP 2: Create Training and Test Sets")
    print("-" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print(f"* Total samples:    {len(X)}")
    print(f"* Training samples: {len(X_train)} (80%)")
    print(f"* Test samples:     {len(X_test)} (20%)")
    print("* random_state:     42")


    # Step 3
    print("\n" + "-" * 70)
    print("STEP 3: Choose and Train a Classifier")
    print("-" * 70)

    classifier_name = "Logistic Regression"
    model = LogisticRegression(max_iter=200, random_state=42)

    print(f"* Selected algorithm: {classifier_name}")
    print(f"* Training model on X_train ({len(X_train)} samples)...")
    model.fit(X_train, y_train)
    print("* Training complete!")


    # Step 4
    print("\n" + "-" * 70)
    print("STEP 4: Make Predictions")
    print("-" * 70)

    y_pred = model.predict(X_test)

    print("* Generated predictions for X_test (stored in 'y_pred').")
    print("\nComparison of Actual vs Predicted (first 10 test samples):")
    print(f"{'Sample #':<10}{'Actual (Index)':<16}{'Actual Name':<16}{'Predicted':<12}{'Predicted Name':<16}{'Match?'}")
    print("-" * 78)
    for i in range(min(10, len(y_test))):
        act_idx = int(y_test[i])
        pred_idx = int(y_pred[i])
        match = "YES" if act_idx == pred_idx else "NO"
        print(f"{i+1:<10}{act_idx:<16}{target_names[act_idx]:<16}{pred_idx:<12}{target_names[pred_idx]:<16}{match}")

    # Step 5
    print("\n" + "-" * 70)
    print("STEP 5: Evaluate the Model")
    print("-" * 70)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nConfusion Matrix:")
    header = f"{'Actual \\ Predicted':<20}" + "".join(f"{name:>14}" for name in target_names)
    print(header)
    print("-" * len(header))
    for i, row in enumerate(cm):
        row_str = f"{target_names[i]:<20}" + "".join(f"{val:>14}" for val in row)
        print(row_str)

    correct_predictions = int(np.trace(cm))
    incorrect_predictions = int(np.sum(cm) - correct_predictions)

    print(f"\n* Correct predictions:   {correct_predictions} / {len(y_test)}")
    print(f"* Incorrect predictions: {incorrect_predictions} / {len(y_test)}")


    # Step 6 
    print("\n" + "-" * 70)
    print("STEP 6: Save the Trained Model")
    print("-" * 70)

    model_filename = "model.joblib"
    joblib.dump(model, model_filename)

    if os.path.exists(model_filename):
        file_size = os.path.getsize(model_filename)
        print(f"* Successfully saved trained model to: '{model_filename}'")
        print(f"* Verification: File exists! (Size: {file_size} bytes)")
    else:
        print(f"* ERROR: Model file '{model_filename}' was not found!")

    # Step 7
    print("\n" + "-" * 70)
    print("STEP 7: Load and Reuse the Model")
    print("-" * 70)

    print(f"* Loading model from '{model_filename}'...")
    loaded_model = joblib.load(model_filename)
    print("* Model loaded successfully without retraining!")

    y_pred_loaded = loaded_model.predict(X_test)
    loaded_accuracy = accuracy_score(y_test, y_pred_loaded)

    print(f"* Original model accuracy: {accuracy:.4f}")
    print(f"* Loaded model accuracy:   {loaded_accuracy:.4f}")

    if np.isclose(accuracy, loaded_accuracy) and np.array_equal(y_pred, y_pred_loaded):
        print("* Verification: MATCH! Both models produced identical predictions and accuracy.")
    else:
        print("* Verification: MISMATCH detected!")


if __name__ == "__main__":
    main()
