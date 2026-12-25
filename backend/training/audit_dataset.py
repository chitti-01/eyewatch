"""Dataset audit for EyeWatch: sizes, aspect ratios, modes, duplicates, sample grids."""
import os, hashlib, json, random
from collections import defaultdict, Counter
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.environ.get("EYEWATCH_DATA", r"F:\archive\dataset_new")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audit")
os.makedirs(OUT, exist_ok=True)
CLASSES = ["Closed", "Open", "no_yawn", "yawn"]
random.seed(0)

stats = {}
hashes = defaultdict(list)
for split in ("train", "test"):
    for c in CLASSES:
        d = os.path.join(DATA, split, c)
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        ws, hs, modes, means = [], [], Counter(), []
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                hashes[hashlib.md5(fh.read()).hexdigest()].append((split, c, f))
            im = Image.open(p)
            modes[im.mode] += 1
            ws.append(im.width); hs.append(im.height)
            means.append(np.asarray(im.convert("L"), dtype=np.float32).mean())
        ws, hs = np.array(ws), np.array(hs)
        ar = ws / hs
        stats[f"{split}/{c}"] = dict(
            n=len(files), width_min=int(ws.min()), width_med=float(np.median(ws)), width_max=int(ws.max()),
            height_min=int(hs.min()), height_med=float(np.median(hs)), height_max=int(hs.max()),
            aspect_min=round(float(ar.min()), 2), aspect_med=round(float(np.median(ar)), 2), aspect_max=round(float(ar.max()), 2),
            modes=dict(modes), gray_mean=round(float(np.mean(means)), 1), gray_std_across_imgs=round(float(np.std(means)), 1))

dups = [v for v in hashes.values() if len(v) > 1]
cross_split = [v for v in dups if len({x[0] for x in v}) > 1]
cross_class = [v for v in dups if len({x[1] for x in v}) > 1]
report = dict(stats=stats, exact_duplicate_groups=len(dups), duplicates_across_train_and_test=len(cross_split),
              duplicates_with_conflicting_labels=len(cross_class),
              example_cross_split=cross_split[:5], example_cross_class=cross_class[:5])
json.dump(report, open(os.path.join(OUT, "dataset_stats.json"), "w"), indent=2)
print(json.dumps(report, indent=2))

# Sample grids: 4 rows (classes) x 10 cols from train + one from test
for split in ("train", "test"):
    fig, axes = plt.subplots(4, 10, figsize=(20, 9))
    for r, c in enumerate(CLASSES):
        d = os.path.join(DATA, split, c)
        files = sorted(os.listdir(d))
        for col, f in enumerate(random.sample(files, 10)):
            im = Image.open(os.path.join(d, f)).convert("RGB")
            axes[r, col].imshow(im)
            axes[r, col].set_title(f"{c} {im.width}x{im.height}", fontsize=8)
            axes[r, col].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"samples_{split}.png"), dpi=70)
    plt.close()
print("saved grids")
