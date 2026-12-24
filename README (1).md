# Facial Expression Recognition

A college Computer Vision project that detects faces in a photo and classifies the expression
as angry, disgust, fear, happy, neutral, sad or surprise.

## How it works
1. OpenCV Haar cascade finds each face.
2. The face is converted to a 48x48 grayscale image.
3. A 4-block CNN (PyTorch, trained on FER-2013) scores 7 expressions.
4. The model runs as ONNX inside a Streamlit web app.

## Run it
    pip install -r requirements.txt
    streamlit run app.py

## Files
- `train.py`: trains and exports the model (Google Colab)
- `app.py`: the web app
- `emotion.onnx`: the trained model

## Results
Test accuracy: (write your number here)

## Limitations
Works best on front-facing, well-lit faces. It reads visible expressions, not true feelings.
