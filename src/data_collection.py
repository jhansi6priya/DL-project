#!/usr/bin/env python3
import cv2, os, argparse
from src.utils import ensure_dir

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True)
parser.add_argument('--out', default='data')
parser.add_argument('--count', type=int, default=200)
parser.add_argument('--skip', type=int, default=5, help='frames between saves')
args = parser.parse_args()

out_dir = os.path.join(args.out, args.name)
ensure_dir(out_dir)

cap = cv2.VideoCapture(0)
count = 0
frame_no = 0
print("Press 's' to save manually, or let it auto save every --skip frames.")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow('capture', frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('s'):
        fname = f"{args.name}_{count:04d}.jpg"
        cv2.imwrite(os.path.join(out_dir, fname), frame)
        print("Saved", fname)
        count += 1
    frame_no += 1
    if frame_no % args.skip == 0:
        fname = f"{args.name}_{count:04d}.jpg"
        cv2.imwrite(os.path.join(out_dir, fname), frame)
        count += 1
    if count >= args.count:
        break
    if k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
