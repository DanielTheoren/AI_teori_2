import numpy as np
import streamlit as st
import tensorflow as tf

# sreamlit app
model = tf.keras.models.load_model("8,9mod.keras")
st.title("Image Classification with ResNet50")
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    img = st.image.load_img(uploaded_file, target_size=(224, 224))
    x = st.image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    preds = model.predict(x)
    decoded_preds = decode_predictions(preds, top=3)[0]

    st.write("Predicted:")
    for pred in decoded_preds:
        st.write(f"{pred[1]}: {pred[2]*100:.2f}%")