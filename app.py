import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import gdown

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Pneumonia Detection App",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Pneumonia Detection from Chest X-Ray")
st.write("Upload a chest X-ray image to check for Pneumonia.")
st.warning("⚠️ This application is for educational purposes only and not for clinical use.")

# -----------------------------
# Download model from Google Drive (if not present)
# -----------------------------
MODEL_PATH = "pneumonia_model.h5"

# 🔴 REPLACE THIS WITH YOUR GOOGLE DRIVE FILE ID
GDRIVE_FILE_ID = "18NXkrAlDX_O8Z-754AT9zTtPJqoSaVLA"

if not os.path.exists(MODEL_PATH):
    with st.spinner("Downloading trained model... Please wait ⏳"):
        gdown.download(
            f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}",
            MODEL_PATH,
            quiet=False
        )

# -----------------------------
# Load trained model
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# -----------------------------
# Image preprocessing function
# -----------------------------
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# -----------------------------
# File uploader
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    processed_image = preprocess_image(image)

    # -----------------------------
    # Prediction
    # -----------------------------
    prediction = model.predict(processed_image)[0][0]

    if prediction > 0.5:
        st.error(f"🦠 Prediction: Pneumonia ({prediction*100:.2f}%)")
    else:
        st.success(f"✅ Prediction: Normal ({(1-prediction)*100:.2f}%)")
