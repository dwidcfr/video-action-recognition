import os
import numpy as np
from extract_video_features import extract_features_from_video
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

VIDEO_FOLDER = "data"

X, y = [], []
for label in os.listdir(VIDEO_FOLDER):
    label_path = os.path.join(VIDEO_FOLDER, label)
    if not os.path.isdir(label_path):
        continue

    print(f"[+] Класс: {label}")
    for file in os.listdir(label_path):
        if not file.endswith((".mp4", ".avi", ".mov")):
            continue

        path = os.path.join(label_path, file)
        features = extract_features_from_video(path)
        if features is not None:
            X.append(features)
            y.append(label)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("\nОтчёт:")
print(classification_report(y_test, y_pred))

joblib.dump(clf, "model_video.pkl")
print("[✓] Модель сохранена в model_video.pkl")