import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps

# Same order as the training folders (alphabetical)
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

@st.cache_resource
def load():
    MODEL_PATH = os.path.join(
    os.path.dirname(_file_),
    "emotion.onnx"
)

brain = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)
    finder = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return brain, finder

def predict(brain, face):
    face = cv2.resize(face, (48, 48)).astype(np.float32)
    face = (face / 255.0 - 0.5) / 0.5  # same as in training
    scores = brain.run(None, {"face": face[None, None]})[0][0]
    e = np.exp(scores - scores.max())
    return e / e.sum()

st.title("Facial expression recognition")
st.write("Take a photo or upload one. The app finds each face and guesses its expression.")

choice = st.radio("Picture source", ["Camera", "Upload"], horizontal=True)
if choice == "Camera":
    file = st.camera_input("Take a photo")
else:
    file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])

if file:
    brain, finder = load()
    img = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = finder.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    if len(faces) == 0:
        st.warning("No face found. Look straight at the camera in good light.")
    else:
        results = []
        thick = max(2, img.shape[1] // 300)
        for n, (x, y, w, h) in enumerate(faces, 1):
            p = predict(brain, gray[y:y+h, x:x+w])
            results.append(p)
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 200, 0), thick)
            cv2.putText(img, f"{n}: {LABELS[p.argmax()]}", (x, max(y-10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, thick * 0.35, (0, 200, 0), thick)
        st.image(img)
        for n, p in enumerate(results, 1):
            st.subheader(f"Face {n}: {LABELS[p.argmax()]} ({p.max():.0%})")
            st.bar_chart({"Probability": dict(zip(LABELS, p.tolist()))})
