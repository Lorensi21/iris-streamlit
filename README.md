# 🌸 Iris Species Predictor

[![Iris CI](https://github.com/Lorensi21/iris-streamlit/actions/workflows/ci.yml/badge.svg)](https://github.com/Lorensi21/iris-streamlit/actions/workflows/ci.yml)

A **PJATK SUML** (Machine Learning Systems) course project: a machine learning model that predicts the species of an Iris flower from four measurements. It's served through a Streamlit web app, packaged with Docker, and tested and published automatically with GitHub Actions.

## Authors

| Name | Student ID |
|---|---|
| Vladyslav Pochtaruk | s27195 |
| Oleksandr Ovdiienko | s30920 |
| Yurii Saviak | s27506 |

## Deliveries

| # | Delivery | What it adds |
|---|---|---|
| 1 | Train, evaluate and save a model | `train_model.py` trains a Logistic Regression on the Iris dataset (80/20 split) and saves it as `model.joblib` |
| 2 | Interactive web app | `app/app.py` (Streamlit UI) and `app/predict.py` (loads the model and returns the species name) |
| 3 | Containerize with Docker | `Dockerfile`, `.dockerignore`, pinned `requirements.txt` |
| 4 | CI with GitHub Actions | `tests/test_app.py` and `.github/workflows/ci.yml`, which test, build and publish the image to GHCR on every push |

## Project structure

```
.
├── .github/workflows/ci.yml   CI pipeline: test → build → publish
├── app/
│   ├── app.py                 Streamlit interface
│   └── predict.py             Model loading and prediction
├── tests/test_app.py          pytest tests for predict()
├── Dockerfile
├── .dockerignore
├── model.joblib               Trained classifier
├── train_model.py             Training script
├── requirements.txt           App and test dependencies (pinned)
└── pytest.ini
```

## Run with Docker

Pull the published image:

```bash
docker run -p 8501:8501 ghcr.io/lorensi21/iris-streamlit:latest
```

The image is multi-platform: it is published for both `linux/amd64` (Intel/AMD: most Windows and Linux PCs, older Intel Macs) and `linux/arm64` (Apple Silicon Macs, ARM servers, Raspberry Pi). Docker picks the right one automatically.

Or build it yourself from the project root:

```bash
docker build -t iris-streamlit .
docker run -p 8501:8501 iris-streamlit
```

Then open http://localhost:8501, enter the four measurements in cm, and click **Predict**.

## Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

To retrain the model:

```bash
python train_model.py
```

## Tests

```bash
python -m pytest -v
```

- `test_prediction_returns_valid_class` checks that a valid flower returns one of `Setosa`, `Versicolor`, `Virginica`.
- `test_out_of_range_input_is_rejected` checks that impossible measurements raise `ValueError` instead of a misleading prediction.

## Input validation

The model was trained on a limited range of measurements, so `predict()` rejects values outside that range (Iris dataset min/max plus a 10% margin):

| Feature | Allowed range (cm) |
|---|---|
| Sepal length | 3.94 – 8.26 |
| Sepal width | 1.76 – 4.64 |
| Petal length | 0.41 – 7.49 |
| Petal width | 0.00 – 2.74 |

In the app, out-of-range input shows a warning instead of a species.

## Continuous integration

Every push runs the **Iris CI** workflow on an Ubuntu runner:

1. Check out the repository
2. Set up Python 3.12 and install dependencies
3. Run `pytest`
4. Build the Docker image for `linux/amd64` and `linux/arm64` (QEMU + Docker Buildx)
5. Log in to GitHub Container Registry using the workflow's `GITHUB_TOKEN`
6. Push the multi-platform image as `ghcr.io/lorensi21/iris-streamlit:latest` and `:<commit-sha>`

If the tests or the build fail, the following steps are skipped and no image is published.
