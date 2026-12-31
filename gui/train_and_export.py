"""Trains the notebook's 3 models and writes models.js for the GUI. Run from the gui folder."""
import base64, json, zipfile
import numpy as np, pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Conv2D, Flatten, MaxPooling2D
from tensorflow.keras.utils import to_categorical, set_random_seed

set_random_seed(42)
def load(name):
    with zipfile.ZipFile(f"../{name}.csv .zip") as z:
        d = pd.read_csv(z.open(f"{name}.csv"))
    return (d.drop(columns="label").values.reshape(-1, 28, 28, 1) / 255).astype("float32"), d["label"].values

x, y = load("mnist_train")
xt, yt = load("mnist_test")
def hidden(): return [Dense(128, activation="relu"), Dense(64, activation="relu")]
specs = {
    "cnn": ([Conv2D(32, 3, activation="relu"), MaxPooling2D(2), Conv2D(64, 3, activation="relu"),
             MaxPooling2D(2), Flatten(), Dense(128, activation="relu")], "adam", 5),
    "ann": ([Flatten(), *hidden()], "adam", 10),
    "perceptron": ([Flatten()], "sgd", 5),
}
out = {}
for name, (layers, opt, epochs) in specs.items():
    m = Sequential([Input((28, 28, 1)), *layers, Dense(10, activation="softmax")])
    m.compile(optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(x, to_categorical(y, 10), epochs=epochs, batch_size=32, verbose=2,
              validation_data=(xt, to_categorical(yt, 10))).history
    pred = m.predict(xt, verbose=0).argmax(1)
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (yt, pred), 1)
    out[name] = {
        "accuracy": float((pred == yt).mean()), "params": int(m.count_params()),
        "confusion": cm.tolist(), "history": [float(v) for v in h["val_accuracy"]],
        "weights": [{"shape": list(w.shape), "data": base64.b64encode(w.astype("<f4").tobytes()).decode()}
                    for w in m.get_weights()],
    }
    m.save(f"{name}.keras")
    np.save(f"/tmp/{name}_ref.npy", m.predict(xt[:50], verbose=0))
np.save("/tmp/xt.npy", xt[:50])
open("models.js", "w").write("window.MODELS=" + json.dumps(out) + ";")
print({k: v["accuracy"] for k, v in out.items()})
