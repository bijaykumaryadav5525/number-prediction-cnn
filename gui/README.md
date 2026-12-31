# Digit reader GUI

**Run:** unzip, then double-click `index.html`. No server or Python needed.

- CNN predict: draw a digit or upload an image.
- Compare models: CNN, ANN, Perceptron accuracy and confusion matrices.
- Report: your tests plus model analysis. "Download report" saves an HTML file (Ctrl+P in it to save as PDF).

**Retrain (optional):** `pip install tensorflow pandas`, then run `python train_and_export.py` inside this folder.
It rewrites `models.js` and the `.keras` files.
