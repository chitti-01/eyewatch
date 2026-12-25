"""Build mouth-crop training data for the Yawn CNN from the ORIGINAL dataset's yawn/no_yawn frames.

The original yawn/no_yawn images are full 640x480 in-car driver frames, NOT mouth crops. At runtime the
detector feeds mouth crops, so we derive mouth crops from the same frames using the same landmark-based
extractor. train frames -> train crops; test frames -> test crops (no cross-split leakage).
"""
import os, sys, json, random
import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from app.regions import FaceRegionExtractor  # noqa: E402

DATA = os.environ.get("EYEWATCH_DATA", r"F:\archive\dataset_new")
OUT = os.path.join(HERE, "training", "data", "mouth")
AUDIT = os.path.join(HERE, "audit")
os.makedirs(AUDIT, exist_ok=True)
ext = FaceRegionExtractor(min_inside=0.6)
random.seed(1)

report, debug_rows = {}, []
for split in ("train", "test"):
    for cls in ("no_yawn", "yawn"):
        src = os.path.join(DATA, split, cls)
        dst = os.path.join(OUT, split, cls)
        os.makedirs(dst, exist_ok=True)
        files = sorted(os.listdir(src))
        ok, fail, statuses = 0, 0, {}
        for f in files:
            img = cv2.imread(os.path.join(src, f))
            r = ext.extract(img)
            statuses[r.status] = statuses.get(r.status, 0) + 1
            if r.mouth is None:
                fail += 1
                continue
            cv2.imwrite(os.path.join(dst, os.path.splitext(f)[0] + ".jpg"), r.mouth.crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            ok += 1
            if len(debug_rows) < 400 and random.random() < 0.02:
                debug_rows.append((split, cls, img, r))
        report[f"{split}/{cls}"] = dict(total=len(files), mouth_crops=ok, failed=fail, statuses=statuses)
        print(split, cls, report[f"{split}/{cls}"], flush=True)

json.dump(report, open(os.path.join(AUDIT, "mouth_crop_report.json"), "w"), indent=2)

# Debug montage: full frame with boxes + eye crops + mouth crop
rows = []
for split, cls, img, r in debug_rows[:8]:
    vis = img.copy()
    x, y, w, h = r.face_box; cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 255, 0), 1)
    for k, e in r.eyes.items():
        x, y, w, h = e.box; cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if r.mouth is not None:
        x, y, w, h = r.mouth.box; cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
    vis = cv2.resize(vis, (320, 240))
    tiles = [vis]
    for k in ("right_eye", "left_eye"):
        e = r.eyes.get(k)
        tiles.append(cv2.resize(e.crop_bgr, (240, 240)) if e is not None else np.zeros((240, 240, 3), np.uint8))
    tiles.append(cv2.resize(r.mouth.crop_bgr, (240, 240)) if r.mouth is not None else np.zeros((240, 240, 3), np.uint8))
    row = np.concatenate([cv2.resize(t, (int(t.shape[1] * 240 / t.shape[0]), 240)) for t in tiles], axis=1)
    cv2.putText(row, f"{split}/{cls}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    rows.append(row)
W = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows]
cv2.imwrite(os.path.join(AUDIT, "landmark_crop_debug.jpg"), np.concatenate(rows[:6], axis=0))
print("done")
