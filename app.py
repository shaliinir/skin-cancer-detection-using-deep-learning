
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Skin Cancer Detection",
    page_icon="🔬",
    layout="centered"
)

# ---------------------------------
# LOAD MODEL AND CLASS NAMES
# ---------------------------------

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "models/skin_cancer_model.keras"
    )

    with open("models/class_names.json", "r") as f:
        class_names = json.load(f)

    return model, class_names


model, class_names = load_model()

# ---------------------------------
# APPLICATION TITLE
# ---------------------------------

st.title("🔬 Skin Cancer Detection System")

st.write(
    "Upload a skin lesion image to explore "
    "the predictions made by our deep learning model."
)

st.info(
    "Educational research prototype only. "
    "This application is not a medical diagnostic tool. "
    "Do not use its predictions to make medical decisions."
)

st.divider()

# ---------------------------------
# IMAGE UPLOAD
# ---------------------------------

st.subheader("Upload Skin Lesion Image")

uploaded_file = st.file_uploader(
    "Choose a skin image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------
# IMAGE PREDICTION
# ---------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Skin Image",
        use_container_width=True
    )

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            # Resize image
            image_resized = image.resize((224, 224))

            # Convert to numpy array
            image_array = np.array(
                image_resized
            ).astype("float32")

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # MobileNetV2 preprocessing
            image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array
            )

            # Predict
            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = np.argmax(
                predictions[0]
            )

            predicted_class = class_names[
                predicted_index
            ]

            confidence = float(
                predictions[0][predicted_index]
            ) * 100

        st.success("Prediction completed!")

        st.subheader("Prediction Result")

        st.write(
            f"**Predicted class:** {predicted_class.upper()}"
        )

        st.metric(
            "Model confidence",
            f"{confidence:.2f}%"
        )

        # Display all class probabilities
        st.subheader("Class-wise Prediction Scores")

        for index, class_name in enumerate(class_names):

            score = float(predictions[0][index])

            st.write(
                f"{class_name.upper()}: {score * 100:.2f}%"
            )

            st.progress(score)

        st.warning(
            "These scores represent model outputs, "
            "not the probability that a person has cancer. "
            "The model is not clinically validated. "
            "Please consult a qualified dermatologist "
            "for medical assessment."
        )

st.divider()

st.caption(
    "Skin Cancer Detection Using Deep Learning | "
    "MobileNetV2 | HAM10000 Dataset"
)
