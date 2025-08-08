import streamlit as st
import tempfile
import joblib
from extract_video_features import extract_features_from_video

st.title("🎥 Human Activity Recognition по видео")

uploaded_file = st.file_uploader("Загрузите видео", type=["mp4", "avi", "mov"])

@st.cache_resource
def load_model():
    return joblib.load("model_video.pkl")

clf = load_model()

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    st.video(uploaded_file)

    st.write("⏳ Обрабатываем видео и извлекаем признаки...")
    features = extract_features_from_video(tmp_path)

    if features is None:
        st.error("⚠️ Не удалось извлечь кадры из видео.")
    else:
        pred = clf.predict(features.reshape(1, -1))[0]
        st.success(f"🧠 Предсказанная активность: **{pred}**")