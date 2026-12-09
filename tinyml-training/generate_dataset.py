import numpy as np
import pandas as pd
import os

np.random.seed(42)

# Configuration: 64 samples per window (~64ms at 1kHz), 6 sensor channels
WINDOW_SIZE = 64
CHANNELS = ["vib_x", "vib_y", "vib_z", "acoustic_db", "current_amp", "temp_c"]

def generate_window(state: str) -> np.ndarray:
    t = np.linspace(0, 1, WINDOW_SIZE)
    
    # Baseline Healthy Signatures (normal motor/powertrain operation)
    vib_x = 0.15 * np.sin(2 * np.pi * 10 * t) + np.random.normal(0, 0.03, WINDOW_SIZE)
    vib_y = 0.15 * np.cos(2 * np.pi * 10 * t) + np.random.normal(0, 0.03, WINDOW_SIZE)
    vib_z = 0.10 * np.sin(2 * np.pi * 20 * t) + np.random.normal(0, 0.02, WINDOW_SIZE)
    acoustic = 52.0 + 1.5 * np.sin(2 * np.pi * 15 * t) + np.random.normal(0, 0.8, WINDOW_SIZE)
    current = 2.4 + 0.1 * np.sin(2 * np.pi * 5 * t) + np.random.normal(0, 0.05, WINDOW_SIZE)
    temp = 41.0 + np.random.normal(0, 0.15, WINDOW_SIZE)

    if state == "healthy":
        pass

    elif state == "bearing_wear":
        # High-frequency micro-impacts in vibration + high-pitched acoustic spike
        high_freq = 0.45 * np.sin(2 * np.pi * 45 * t) * (np.random.rand(WINDOW_SIZE) > 0.6)
        vib_x += high_freq + np.random.normal(0, 0.12, WINDOW_SIZE)
        vib_z += 0.35 * np.cos(2 * np.pi * 50 * t)
        acoustic += 14.5 + np.random.normal(0, 2.5, WINDOW_SIZE)
        temp += 4.5

    elif state == "shaft_imbalance":
        # Strong low-frequency 1x RPM rotational wobble on X and Y axes
        vib_x += 0.85 * np.sin(2 * np.pi * 10 * t)
        vib_y += 0.85 * np.cos(2 * np.pi * 10 * t)
        acoustic += 6.0
        current += 0.35

    elif state == "electrical_overload":
        # Current surge + 2x line-frequency ripple + gradual heating
        current += 1.65 + 0.45 * np.sin(2 * np.pi * 25 * t)
        vib_z += 0.25 * np.sin(2 * np.pi * 30 * t)
        temp += 9.0

    elif state == "thermal_stress":
        # Lubrication breakdown / cooling failure signature
        temp += 22.5 + np.linspace(0, 1.5, WINDOW_SIZE)
        acoustic += 5.5
        current += 0.4

    return np.stack([vib_x, vib_y, vib_z, acoustic, current, temp], axis=-1)

def build_dataset():
    os.makedirs("data", exist_ok=True)
    
    # 2,000 healthy windows for training, 300 healthy + 150 per fault for testing
    train_healthy = np.array([generate_window("healthy") for _ in range(2000)], dtype=np.float32)
    
    test_X, test_y, test_labels = [], [], []
    counts = {
        "healthy": 300,
        "bearing_wear": 150,
        "shaft_imbalance": 150,
        "electrical_overload": 150,
        "thermal_stress": 150
    }
    
    for label, count in counts.items():
        for _ in range(count):
            test_X.append(generate_window(label))
            test_y.append(0 if label == "healthy" else 1)  # 0 = Normal, 1 = Anomaly
            test_labels.append(label)

    test_X = np.array(test_X, dtype=np.float32)
    test_y = np.array(test_y, dtype=np.int32)

    np.save("data/train_healthy.npy", train_healthy)
    np.save("data/test_X.npy", test_X)
    np.save("data/test_y.npy", test_y)
    pd.DataFrame({"fault_type": test_labels, "binary_label": test_y}).to_csv("data/test_metadata.csv", index=False)

    print(f"Dataset generated successfully!")
    print(f"Train Healthy Shape : {train_healthy.shape}")
    print(f"Test Set Shape      : {test_X.shape} (Normal: {np.sum(test_y==0)}, Anomaly: {np.sum(test_y==1)})")

if __name__ == "__main__":
    build_dataset()