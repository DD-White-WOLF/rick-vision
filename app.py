import streamlit as st
import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

st.title("Rick Vision")
st.caption("Handwritten Digit Recognition")

model = joblib.load("digit_model.joblib")
digits = load_digits()

index = st.slider(
    "Select an image",
    0, len(digits.images) - 1, 0
)

image = digits.images[index]

fig, ax = plt.subplots()
ax.imshow(image, cmap="gray")
ax.axis("off")
st.pyplot(fig)
plt.close(fig)

if st.button("Recognize Digit"):
    prediction = model.predict(
        image.reshape(1, -1) / 16.0
    )[0]

    st.metric("Predicted Digit", int(prediction))
    st.write("Actual Digit:", digits.target[index])
    
    from PIL import Image, ImageOps
from PIL import Image, ImageOps
import numpy as np

st.subheader("Upload Your Handwritten Digit")

file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if file:
    image = Image.open(file)
    image = ImageOps.exif_transpose(image).convert("L")

    st.image(image, caption="Original image", width=200)

    if st.button("Predict Uploaded Digit"):

        if np.mean(image) > 128:
            image = ImageOps.invert(image)

        image = ImageOps.autocontrast(image)

        box = image.point(
            lambda p: 255 if p > 40 else 0
        ).getbbox()

        if box is None:
            st.warning("No digit detected.")
            st.stop()

        image = image.crop(box)
        image = ImageOps.contain(image, (6, 6))

        canvas = Image.new("L", (8, 8), 0)

        canvas.paste(image, (
            (8 - image.width) // 2,
            (8 - image.height) // 2
        ))

        st.image(canvas, caption="Processed digit", width=160)

        pixels = np.array(canvas).reshape(1, 64) / 255.0

        prediction = model.predict(pixels)[0]

        st.metric("Recognized Digit", int(prediction))