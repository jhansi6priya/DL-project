import os, cv2, numpy as np

HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p)

def detect_largest_face(gray_img, scaleFactor=1.1, minNeighbors=5):
    cascade = cv2.CascadeClassifier(HAAR_PATH)
    faces = cascade.detectMultiScale(gray_img, scaleFactor=scaleFactor, minNeighbors=minNeighbors)
    if len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
    return faces[0]  # x,y,w,h
