import gradio as gr
import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model

# Load model + encoder
model = load_model("language_model.h5")
le = pickle.load(open("label_encoder.pkl", "rb"))

# Feature extraction (same as training)
def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3)

    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < 128:
        pad_width = 128 - mel_db.shape[1]
        mel_db = np.pad(mel_db, pad_width=((0,0),(0,pad_width)))
    else:
        mel_db = mel_db[:, :128]

    return mel_db

# Prediction function
def predict_language(audio):
    features = extract_features(audio)
    features = features.reshape(1, features.shape[0], features.shape[1], 1)

    prediction = model.predict(features)
    class_index = np.argmax(prediction)

    language = le.inverse_transform([class_index])[0]
    confidence = float(np.max(prediction))

    return f"Language: {language} | Confidence: {confidence:.2f}"

# Gradio UI
interface = gr.Interface(
    fn=predict_language,
    inputs=gr.Audio(type="filepath"),
    outputs="text",
    title="Indian Language Detector 🎤",
    description="Upload audio and detect language"
)

interface.launch()