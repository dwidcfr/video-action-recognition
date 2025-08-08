import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

IMAGE_SIZE = (224, 224)
mobilenet = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

def extract_features_from_video(video_path, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0

    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        img = cv2.resize(frame, IMAGE_SIZE)
        img = image.img_to_array(img)
        img = preprocess_input(img)
        frames.append(img)
        count += 1

    cap.release()

    if len(frames) == 0:
        return None

    frames = np.array(frames)
    features = mobilenet.predict(frames, verbose=0)
    return np.mean(features, axis=0)