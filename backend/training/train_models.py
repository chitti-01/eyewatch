import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

EYE_DATASET_TRAIN = r"F:\archive\dataset_new\train"
EYE_DATASET_TEST = r"F:\archive\dataset_new\test"
MOUTH_DATASET_TRAIN = r"E:\DL_Project\backend\training\data\mouth\train"
MOUTH_DATASET_TEST = r"E:\DL_Project\backend\training\data\mouth\test"

AUDIT_DIR = r"E:\DL_Project\backend\audit"
MODELS_DIR = r"E:\DL_Project\backend\models"
os.makedirs(AUDIT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

def build_proven_cnn(num_classes=2, name="cnn_classifier"):
    """
    Proven spatial-aware CNN matching the original notebook architecture:
    3 Conv2D blocks with spatial Flatten() and Dense classification.
    Rescaling(1./255) is embedded at the input so raw [0..255] images are seamlessly handled.
    """
    model = keras.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Rescaling(1.0 / 255.0),
        
        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        
        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        
        # Spatial Flatten & Classifier
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ], name=name)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def plot_curves(history, title, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Acc', color='royalblue')
    ax1.plot(history.history['val_accuracy'], label='Val Acc', color='coral')
    ax1.set_title(f"{title} - Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss', color='royalblue')
    ax2.plot(history.history['val_loss'], label='Val Loss', color='coral')
    ax2.set_title(f"{title} - Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_cm(cm, class_names, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names, yticklabels=class_names,
           title=f"{title} - Confusion Matrix",
           ylabel='Actual label',
           xlabel='Predicted label')
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def evaluate_and_save(model, test_ds, class_names, model_name, curve_path, cm_path):
    y_true = []
    y_pred = []
    
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    cm = confusion_matrix(y_true, y_pred)
    plot_cm(cm, class_names, model_name, cm_path)
    
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    acc = accuracy_score(y_true, y_pred)
    
    print(f"\n--- {model_name} Test Results ---")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    return {
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }

def train_eye_model():
    print("=" * 60)
    print("TRAINING EYE STATE CNN (Closed vs Open)")
    print("=" * 60)
    
    classes = ["Closed", "Open"]
    
    train_ds = keras.utils.image_dataset_from_directory(
        EYE_DATASET_TRAIN,
        labels="inferred",
        label_mode="int",
        class_names=classes,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42
    )
    
    val_ds = keras.utils.image_dataset_from_directory(
        EYE_DATASET_TEST,
        labels="inferred",
        label_mode="int",
        class_names=classes,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    model = build_proven_cnn(num_classes=2, name="Eye_CNN")
    model.summary()
    
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)
    ]
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    
    # Save curves
    curve_path = os.path.join(AUDIT_DIR, "eye_training_curves.png")
    plot_curves(history, "Eye State CNN", curve_path)
    
    # Evaluate
    cm_path = os.path.join(AUDIT_DIR, "eye_confusion_matrix.png")
    metrics = evaluate_and_save(model, val_ds, classes, "Eye State CNN", curve_path, cm_path)
    
    # Save model
    model_save_path = os.path.join(MODELS_DIR, "Eye_CNN.keras")
    model.save(model_save_path)
    print(f"Saved Eye CNN to: {model_save_path}")
    
    return metrics

def train_yawn_model():
    print("=" * 60)
    print("TRAINING YAWN DETECTION CNN (no_yawn vs yawn)")
    print("=" * 60)
    
    classes = ["no_yawn", "yawn"]
    
    train_ds = keras.utils.image_dataset_from_directory(
        MOUTH_DATASET_TRAIN,
        labels="inferred",
        label_mode="int",
        class_names=classes,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42
    )
    
    val_ds = keras.utils.image_dataset_from_directory(
        MOUTH_DATASET_TEST,
        labels="inferred",
        label_mode="int",
        class_names=classes,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    model = build_proven_cnn(num_classes=2, name="Yawn_CNN")
    model.summary()
    
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)
    ]
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    
    # Save curves
    curve_path = os.path.join(AUDIT_DIR, "yawn_training_curves.png")
    plot_curves(history, "Yawn Detection CNN", curve_path)
    
    # Evaluate
    cm_path = os.path.join(AUDIT_DIR, "yawn_confusion_matrix.png")
    metrics = evaluate_and_save(model, val_ds, classes, "Yawn Detection CNN", curve_path, cm_path)
    
    # Save model
    model_save_path = os.path.join(MODELS_DIR, "Yawn_CNN.keras")
    model.save(model_save_path)
    print(f"Saved Yawn CNN to: {model_save_path}")
    
    return metrics

if __name__ == "__main__":
    results = {}
    results["eye_cnn"] = train_eye_model()
    results["yawn_cnn"] = train_yawn_model()
    
    with open(os.path.join(AUDIT_DIR, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved evaluation metrics to {os.path.join(AUDIT_DIR, 'evaluation_results.json')}")
