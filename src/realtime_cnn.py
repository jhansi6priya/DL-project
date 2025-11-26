#!/usr/bin/env python3
import cv2, numpy as np, joblib, argparse
from tensorflow.keras.models import load_model
from src.utils import detect_largest_face

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='models/cnn_face_model.h5')
parser.add_argument('--labels', default='models/label_map.joblib')
parser.add_argument('--size', type=int, default=100)
args = parser.parse_args()

model = load_model(args.model)
label_map = joblib.load(args.labels)
# invert label map: idx -> name
idx2name = {int(k): v for k,v in label_map.items()}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rect = detect_largest_face(gray)
    if rect is not None:
        x,y,w,h = rect
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (args.size, args.size))
        X = face.astype('float32') / 255.0
        X = X[np.newaxis, ..., np.newaxis]
        preds = model.predict(X)
        idx = int(preds.argmax())
        conf = float(preds.max())
        name = idx2name.get(idx, 'Unknown')
        label = f"{name} {conf:.2f}"
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow('CNN Face Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
