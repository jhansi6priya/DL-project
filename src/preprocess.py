#!/usr/bin/env python3
import cv2, os, argparse
from src.utils import detect_largest_face, ensure_dir

parser = argparse.ArgumentParser()
parser.add_argument('--input', default='data')
parser.add_argument('--output', default='data_processed')
parser.add_argument('--size', type=int, default=100)   # square size
parser.add_argument('--save-pgm', action='store_true', help='save output as .pgm')
args = parser.parse_args()

ensure_dir(args.output)
haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

for person in sorted(os.listdir(args.input)):
    p_in = os.path.join(args.input, person)
    if not os.path.isdir(p_in):
        continue
    p_out = os.path.join(args.output, person)
    ensure_dir(p_out)
    for fname in sorted(os.listdir(p_in)):
        in_path = os.path.join(p_in, fname)
        img = cv2.imread(in_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rect = detect_largest_face(gray)
        if rect is None:
            continue
        x,y,w,h = rect
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (args.size, args.size))
        base = os.path.splitext(fname)[0]
        out_fname = base + ('.pgm' if args.save_pgm else '.png')
        cv2.imwrite(os.path.join(p_out, out_fname), face)

print("Preprocessing finished.")
