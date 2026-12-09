import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. Load Dataset
train_X = np.load("data/train_healthy.npy")
test_X = np.load("data/test_X.npy")
test_y = np.load("data/test_y.npy")

# 2. Min-Max Normalization (saved so ESP32-S3 uses exact same scaling)
feat_min = train_X.min(axis=(0, 1))
feat_max = train_X.max(axis=(0, 1))

def normalize(x):
    return (x - feat_min) / (feat_max - feat_min + 1e-8)

train_X_norm = normalize(train_X)
test_X_norm = normalize(test_X)

# 3. Lightweight 1D-CNN Autoencoder (Optimized for ESP32-S3 RAM & Vector Ops)
def build_autoencoder(window_size=64, channels=6):
    inputs = tf.keras.Input(shape=(window_size, channels))
    
    # Encoder
    x = tf.keras.layers.Conv1D(16, kernel_size=3, strides=2, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.Conv1D(8, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    
    # Bottleneck (Latent Space)
    encoded = tf.keras.layers.Conv1D(4, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    
    # Decoder
    x = tf.keras.layers.UpSampling1D(size=2)(encoded)
    x = tf.keras.layers.Conv1D(8, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.UpSampling1D(size=2)(x)
    x = tf.keras.layers.Conv1D(16, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.UpSampling1D(size=2)(x)
    outputs = tf.keras.layers.Conv1D(channels, kernel_size=3, padding="same", activation="sigmoid")(x)
    
    model = tf.keras.Model(inputs, outputs, name="NeuroTwin_1D_CAE")
    model.compile(optimizer="adam", loss="mse")
    return model

model = build_autoencoder()
model.summary()

# 4. Train Unsupervised on Healthy Data Only
history = model.fit(
    train_X_norm, train_X_norm,
    epochs=25,
    batch_size=32,
    validation_split=0.15,
    verbose=1
)

# 5. Compute Reconstruction Error Threshold (Mean + 3*Std on Healthy Validation)
train_pred = model.predict(train_X_norm, verbose=0)
train_mse = np.mean(np.square(train_X_norm - train_pred), axis=(1, 2))
threshold = float(np.mean(train_mse) + 3.0 * np.std(train_mse))

# 6. Evaluate on Test Set (IEEE Metrics)
test_pred = model.predict(test_X_norm, verbose=0)
test_mse = np.mean(np.square(test_X_norm - test_pred), axis=(1, 2))
y_pred = (test_mse > threshold).astype(int)

print("\n" + "="*55)
print("NEUROTWIN-AI TINYML EVALUATION REPORT (IEEE METRICS)")
print("="*55)
print(f"Anomaly Threshold (MSE) : {threshold:.6f}")
print(f"ROC-AUC Score           : {roc_auc_score(test_y, test_mse):.4f}")
print("\nClassification Report:")
print(classification_report(test_y, y_pred, target_names=["Healthy", "Micro-Fault"]))
print("Confusion Matrix:")
print(confusion_matrix(test_y, y_pred))

# 7. Export INT8 Quantized TFLite Model + C Header for ESP32-S3
os.makedirs("exported_model", exist_ok=True)

def representative_dataset():
    for i in range(200):
        yield [train_X_norm[i:i+1].astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_int8_model = converter.convert()
tflite_path = "exported_model/neurotwin_int8.tflite"
with open(tflite_path, "wb") as f:
    f.write(tflite_int8_model)

# Convert .tflite to C byte array (model_data.h) for ESP32-S3 firmware
hex_array = ", ".join(f"0x{b:02x}" for b in tflite_int8_model)
c_header = f"""// Auto-generated NeuroTwin-AI INT8 TinyML Model
#ifndef NEUROTWIN_MODEL_DATA_H
#define NEUROTWIN_MODEL_DATA_H

const unsigned int neurotwin_model_len = {len(tflite_int8_model)};
alignas(8) const unsigned char neurotwin_model_data[] = {{
  {hex_array}
}};

const float ANOMALY_THRESHOLD = {threshold:.6f}f;
const float FEAT_MIN[6] = {{{", ".join(f"{v:.4f}f" for v in feat_min)}}};
const float FEAT_MAX[6] = {{{", ".join(f"{v:.4f}f" for v in feat_max)}}};

#endif
"""

with open("../firmware-esp32s3/model_data.h", "w") as f:
    f.write(c_header)

with open("exported_model/scaler_params.json", "w") as f:
    json.dump({"min": feat_min.tolist(), "max": feat_max.tolist(), "threshold": threshold}, f, indent=2)

print(f"\nExported INT8 TFLite Model : {tflite_path} ({len(tflite_int8_model)/1024:.2f} KB)")
print("Exported ESP32-S3 Header   : ../firmware-esp32s3/model_data.h")