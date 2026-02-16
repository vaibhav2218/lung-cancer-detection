import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

MODEL_PATH = "models/lung_cancer_model.h5"
CLASS_NAMES = ["Benign", "Malignant", "Normal"]


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


def preprocess_image(image: Image.Image) -> np.ndarray:
    resized = image.resize((224, 224)).convert("RGB")
    arr = img_to_array(resized) / 255.0
    return np.expand_dims(arr, axis=0)


def main():
    st.set_page_config(page_title="Lung Cancer Detector", page_icon="L", layout="centered")
    st.title("Lung Cancer Detection")
    st.write("Upload a lung CT/X-ray image to predict the class.")

    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    try:
        model = get_model()
    except Exception as exc:
        st.error("Could not load model file at models/lung_cancer_model.h5")
        st.code(str(exc))
        return

    input_tensor = preprocess_image(image)
    probs = model.predict(input_tensor, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0

    st.subheader("Prediction")
    st.success(f"{pred_label} ({confidence:.2f}% confidence)")

    st.subheader("Class Probabilities")
    for idx, name in enumerate(CLASS_NAMES):
        st.write(f"{name}: {probs[idx] * 100:.2f}%")


if __name__ == "__main__":
    main()
