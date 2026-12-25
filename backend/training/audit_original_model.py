"""Audit the existing 4-class EyeWatch model on the ORIGINAL test split.

Preprocessing mirrors the notebook exactly: PIL RGB load -> bilinear resize to 128x128
(aspect ratio NOT preserved, as tf.keras image_dataset_from_directory does) -> /255.
Also tests the model with the *backend's* resize (cv2.INTER_AREA) and with a cross-region
test: how does the 4-class model react when it is shown the "wrong" region (eye vs mouth)?
"""
import os, json
import numpy as np
from PIL import Image
import tensorflow as tf
import keras
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("EYEWATCH_DATA", r"F:\archive\dataset_new")
OUT = os.path.join(HERE, "audit")
CLASSES = ["Closed", "Open", "no_yawn", "yawn"]
model = keras.models.load_model(os.path.join(HERE, "models", "EyeWatch_Final_Model.keras"))
print("input", model.input_shape, "output", model.output_shape)

def load(split):
    X, y = [], []
    for i, c in enumerate(CLASSES):
        d = os.path.join(DATA, split, c)
        for f in sorted(os.listdir(d)):
            im = Image.open(os.path.join(d, f)).convert("RGB").resize((128, 128), Image.BILINEAR)
            X.append(np.asarray(im, dtype=np.float32) / 255.0); y.append(i)
    return np.stack(X), np.array(y)

Xt, yt = load("test")
p = model.predict(Xt, batch_size=64, verbose=0)
yp = p.argmax(1)
acc = float((yp == yt).mean())
print("4-class TEST accuracy:", acc)
rep = classification_report(yt, yp, target_names=CLASSES, output_dict=True)
print(classification_report(yt, yp, target_names=CLASSES))
cm = confusion_matrix(yt, yp)
print(cm)
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues", values_format="d")
plt.title("Original 4-class model - test confusion matrix")
plt.savefig(os.path.join(OUT, "original_model_confusion.png"), dpi=90); plt.close()

# Group-level view: is the eye-vs-mouth *group* separable? (needed to tell if the model "knows" the region)
grp = np.array([0, 0, 1, 1])
group_acc = float((grp[yp] == grp[yt]).mean())
print("eye-group vs mouth-group accuracy:", group_acc)

# Mass behaviour: how much probability does it put on the correct pair?
eye_mask = yt < 2
print("mean prob mass on eye classes for true eye imgs  :", float(p[eye_mask][:, :2].sum(1).mean()))
print("mean prob mass on mouth classes for true mouth imgs:", float(p[~eye_mask][:, 2:].sum(1).mean()))

# Cross-region: feed MOUTH crops and read the eye pair, and vice versa -> shows why a shared model can't be used per-region
print("Mouth crops: mean P(Closed)+P(Open) =", float(p[~eye_mask][:, :2].sum(1).mean()))
print("Eye crops  : mean P(no_yawn)+P(yawn) =", float(p[eye_mask][:, 2:].sum(1).mean()))

# Resize-method sensitivity (backend used cv2.INTER_AREA)
import cv2
def load_cv(split):
    X = []
    for c in CLASSES:
        d = os.path.join(DATA, split, c)
        for f in sorted(os.listdir(d)):
            im = cv2.cvtColor(cv2.imread(os.path.join(d, f)), cv2.COLOR_BGR2RGB)
            X.append(cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
    return np.stack(X)
yp2 = model.predict(load_cv("test"), batch_size=64, verbose=0).argmax(1)
print("4-class accuracy with cv2 INTER_AREA resize:", float((yp2 == yt).mean()))

json.dump(dict(test_accuracy=acc, report=rep, confusion=cm.tolist(), group_accuracy=group_acc,
               acc_cv2_inter_area=float((yp2 == yt).mean())), open(os.path.join(OUT, "original_model_eval.json"), "w"), indent=2)
