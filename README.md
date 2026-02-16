# Lung Cancer Detection

Lung cancer CT/X-ray image classification with a Streamlit frontend.

## Frontend

This repository now includes a web frontend built with Streamlit:

- Upload a CT/X-ray image
- Run model prediction
- View predicted class and confidence

## Project Structure

- `app.py` - Streamlit frontend application
- `requirements.txt` - Python dependencies
- `models/lung_cancer_model.h5` - trained model file (place this before running)

## Run Locally

1. Create and activate a virtual environment.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Start frontend:
   `streamlit run app.py`

## Notes

- Expected classes: `Benign`, `Malignant`, `Normal`
- Input image is resized to `224 x 224`
