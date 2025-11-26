#!/usr/bin/env python3
import argparse, os, numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import joblib

parser = argparse.ArgumentParser()
parser.add_argument('--datafile', default='dataset.npz')
parser.add_argument('--out', default='models/cnn_face_model.h5')
parser.add_argument('--epochs', type=int, default=40)
parser.add_argument('--batch', type=int, default=32)
parser.add_argument('--lr', type=float, default=1e-3)
args = parser.parse_args()

npz = np.load(args.datafile, allow_pickle=True)
X_train, y_train = npz['X_train'], npz['y_train']
X_val, y_val = npz['X_val'], npz['y_val']
X_test, y_test = npz['X_test'], npz['y_test']
label_map = npz['labels'].item()

num_classes = len(set(y_train))

input_shape = X_train.shape[1:]  # H,W,1

datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    shear_range=0.05,
    zoom_range=0.05,
    horizontal_flip=True
)
datagen.fit(X_train)

model = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.4),
    Dense(num_classes, activation='softmax')
])
model.compile(optimizer=Adam(args.lr), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

ensure_dir = lambda p: os.makedirs(p, exist_ok=True)
ensure_dir(os.path.dirname(args.out))

callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    ModelCheckpoint(args.out, save_best_only=True, monitor='val_loss')
]

history = model.fit(datagen.flow(X_train, y_train, batch_size=args.batch),
                    validation_data=(X_val, y_val),
                    epochs=args.epochs,
                    callbacks=callbacks,
                    steps_per_epoch=max(1, len(X_train)//args.batch))

print("Evaluate on test set:")
res = model.evaluate(X_test, y_test, verbose=1)
print(res)

# save labels
joblib.dump(label_map, 'models/label_map.joblib')
print("Model and label map saved.")
