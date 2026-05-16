"""
TinyML Cosine Predictor - Custom Version
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

# =========================
# Settings
# =========================
SEED = 123
SAMPLES = 1000
EPOCHS = 200
BATCH = 32
NOISE = 0.1

OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# Data
# =========================
def make_data(n=SAMPLES):
    np.random.seed(SEED)

    x_vals = np.random.uniform(0, 2*np.pi, n).astype(np.float32)
    noise = np.random.normal(0, NOISE, n).astype(np.float32)
    y_vals = np.cos(x_vals) + noise

    return x_vals.reshape(-1, 1), y_vals.reshape(-1, 1)


def split_data(x, y):
    idx = np.random.permutation(len(x))
    x, y = x[idx], y[idx]

    t1 = int(0.6 * len(x))
    t2 = int(0.8 * len(x))

    return (x[:t1], y[:t1]), (x[t1:t2], y[t1:t2]), (x[t2:], y[t2:])


# =========================
# Model
# =========================
def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu", input_shape=(1,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


# =========================
# Plots
# =========================
def draw_loss(history):
    plt.figure()
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.legend()
    plt.savefig(os.path.join(OUT_DIR, "loss_plot.png"))
    plt.close()


def draw_prediction(model):
    x_line = np.linspace(0, 2*np.pi, 300)
    y_real = np.cos(x_line)
    y_model = model.predict(x_line, verbose=0)

    plt.figure()
    plt.plot(x_line, y_real, label="real")
    plt.plot(x_line, y_model, label="predicted")
    plt.legend()
    plt.savefig(os.path.join(OUT_DIR, "cosine_compare.png"))
    plt.close()


# =========================
# TFLite Conversion
# =========================
def convert_models(model, x_train):

    # Float
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    float_model = conv.convert()

    with open("cosine_float.tflite", "wb") as f:
        f.write(float_model)

    # INT8
    def rep_data():
        for i in range(100):
            yield [x_train[i:i+1].astype(np.float32)]

    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8

    int8_model = conv.convert()

    with open("cosine_int8.tflite", "wb") as f:
        f.write(int8_model)

    print("Models saved ✅")


# =========================
# Model.h Generator
# =========================
def generate_header():
    with open("cosine_int8.tflite", "rb") as f:
        data = f.read()

    with open("model.h", "w") as f:
        f.write("const unsigned char g_model[] = {\n")

        for i in range(0, len(data), 12):
            chunk = data[i:i+12]
            line = ", ".join(f"0x{b:02x}" for b in chunk)
            f.write("  " + line + ",\n")

        f.write("};\n")
        f.write(f"const unsigned int g_model_len = {len(data)};\n")

    print("model.h generated ✅")


# =========================
# MAIN
# =========================
def main():

    # Data
    x, y = make_data()
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_data(x, y)

    # Model
    model = create_model()

    # Train
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH
    )

    # Evaluate
    loss, mae = model.evaluate(x_test, y_test)
    print("MAE:", mae)

    # Plots
    draw_loss(history)
    draw_prediction(model)

    # Convert
    convert_models(model, x_train)

    # Header
    generate_header()

    print("All done 🚀")


if __name__ == "__main__":
    main()