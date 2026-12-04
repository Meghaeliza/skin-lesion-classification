
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="Skin Lesion Classification",
    page_icon="🔬",
    layout="centered"
)

st.title("🔬 Skin Lesion Classification")
st.write(
    "Upload a skin lesion image to see the model's predicted class."
)

@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model("fine_tuned_best_model.keras")

    with open("class_names.json", "r") as file:
        class_names = json.load(file)

    return model, class_names

model, class_names = load_model_and_classes()

uploaded_file = st.file_uploader(
    "Upload a skin lesion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify Image"):

        img_array = np.array(image)
        img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

        img_tensor = tf.image.resize_with_pad(
            img_tensor, 224, 224
        )

        img_tensor = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_tensor
        )

        img_tensor = tf.expand_dims(img_tensor, axis=0)

        predictions = model.predict(img_tensor, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index]) * 100

        st.subheader("Prediction Result")
        st.write(f"**Predicted Class:** {predicted_class}")
        st.write(f"**Confidence:** {confidence:.2f}%")

        st.subheader("Class Probabilities")

        for i, class_name in enumerate(class_names):
            st.write(f"{class_name}: {predictions[i] * 100:.2f}%")

st.warning(
    "Educational project only. This model is not a medical diagnostic "
    "tool. Please consult a qualified healthcare professional about "
    "any skin concerns."
)
