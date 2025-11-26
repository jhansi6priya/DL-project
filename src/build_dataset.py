#!/usr/bin/env python3
import os, numpy as np, argparse
from sklearn.model_selection import train_test_split
import cv2

parser = argparse.ArgumentParser()
parser.add_argument('--dir', default='data_processed')
parser.add_argument('--size', type=int, default=100)
parser.add_argument('--out', default='dataset.npz')
args = parser.parse_args()

X, y, labels = [], [], []
label_map = {}
for idx, person in enumerate(sorted(os.listdir(args.dir))):
    p = os.path.join(args.dir, person)
    if not os.path.isdir(p): continue
    label_map[idx] = person
    for f in os.listdir(p):
        img = cv2.imread(os.path.join(p,f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (args.size, args.size))
        X.append(img.astype('float32') / 255.0)
        y.append(idx)

X = np.array(X)[..., np.newaxis]  # shape: (N, H, W, 1)
y = np.array(y)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

np.savez(args.out, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test, labels=label_map)
print("Saved dataset to", args.out)
