import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout='centered'
)

st.title('Plant Disease Detection App')
st.markdown('#### Upload a plant leaf image and get disease prediction')

#Loading the model

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "my_model.h5")
    return tf.keras.models.load_model(model_path)

model = load_model()


#Load class labels

@st.cache_resource

def load_class_indices():
    json_path = os.path.join(os.path.dirname(__file__), "class_indices.h5")
    with open(json_path, "r") as f:
        class_indices = json.load(f)
    return {int(k): v for k, v in class_indices.items()}

class_indices = load_class_indices()

#Image preprocessing

def preprocess_image(image):
    image = image.resize((224, 224))
    img_array = np.array(image)
    image_array = img_array.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis = 0)
    return img_array

#File Upload
uploaded_file = st.file_uploader(
    "Upload a leaf image", 
    type = ['jpg', 'jpeg', 'png']
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded image', use_container_width=True)

    processed_image = preprocess_image(image)

    with st.spinner("Analyzing leaf.."):
        prediction = model.predict(processed_image)
        predicted_index = np.argmax(prediction)
        predicted_class = class_indices[predicted_index]
        confidence = np.max(prediction)*100

    st.success(f"Predicted class: {predicted_class}")
    st.info(f"Confidence: {confidence}")

else:
    st.info("Please upload a image to start prediction")