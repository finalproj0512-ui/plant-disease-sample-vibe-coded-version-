import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Paddy Disease Checker", page_icon="🌾")

@st.cache_resource
def load():
    model = tf.keras.models.load_model("paddy_mobilenetv2.keras")
    labels = json.load(open("labels.json"))
    return model, labels

model, labels = load()
IMG = 224

def pretty(name):
    return "Healthy" if name.lower() in ("normal", "healthy") else name.replace("_", " ").title()

def predict(img):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG, IMG))
    arr = np.asarray(img, dtype="float32")[None]     # raw 0-255; the model rescales inside
    return model.predict(arr, verbose=0)[0]

st.title("🌾 Paddy Disease Checker")
st.caption("Practice model trained on Tamil Nadu paddy leaf photos. "
           "Not a substitute for an agriculture officer or KVK.")

source = st.radio("Photo source", ["Upload a photo", "Use camera"], horizontal=True)
if source == "Upload a photo":
    file = st.file_uploader("Choose a leaf photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo of the leaf")

if file:
    img = Image.open(file)
    st.image(img, width=350)
    p = predict(img)
    order = p.argsort()[::-1][:3]
    top, conf = labels[order[0]], float(p[order[0]])

    if pretty(top) == "Healthy":
        st.success(f"Healthy leaf ({conf:.0%} confident)")
    else:
        st.error(f"Likely: {pretty(top)} ({conf:.0%} confident)")
    if conf < 0.6:
        st.warning("The model is not sure. Take a clearer, closer photo of one leaf, "
                   "or ask an agriculture officer.")

    st.subheader("Top 3 guesses")
    for i in order:
        st.write(f"{pretty(labels[i])}: {p[i]:.0%}")
        st.progress(float(p[i]))
