# MNIST Number Prediction: Perceptron, ANN, and CNN

This project explores handwritten-digit recognition with three neural-network approaches: a single-layer Perceptron, a dense artificial neural network (ANN), and a convolutional neural network (CNN). The Colab notebook trains and evaluates the models on MNIST; a standalone browser GUI lets you try digit predictions and compare the models.

## Google Colab workflow

> **Google Colab is the notebook environment for this project; no Jupyter setup is needed.** Open the provided `.ipynb` file in Colab. It mounts Google Drive and reads the MNIST CSV archives from `MyDrive/CNN_Project`.

1. Open [Google Colab](https://colab.research.google.com/) and upload `number_Predicit_Project.ipynb` using **File → Upload notebook**.
2. In Google Drive, create a folder named `CNN_Project` in **My Drive**.
3. Put these two archives in that folder, keeping their filenames unchanged:
   - `mnist_train.csv .zip`
   - `mnist_test.csv .zip`
4. Run the Colab cells from top to bottom and approve the Google Drive mount prompt.

The Colab notebook reads the CSV files from inside those ZIP archives, preprocesses the 28×28 images, trains all three models, and includes accuracy plots, prediction examples, and a CNN confusion matrix.

## Browser GUI

Open [`gui/index.html`](gui/index.html) in a browser. The GUI runs locally without Python or a server. It includes:

- Drawing or uploading a digit for prediction.
- CNN confidence and a visualization of its input and first-layer filters.
- CNN, ANN, and Perceptron comparisons, including test accuracy and confusion matrices.
- A report of your tested inputs, with an optional actual-digit label and HTML download.

The browser models and weights are bundled in [`gui/models.js`](gui/models.js). The `.keras` files are optional training exports. To retrain and regenerate the GUI model data, install TensorFlow and pandas, then run `python train_and_export.py` from the `gui` directory.

## Screenshots

| Digit reader | Model comparison | Report |
| --- | --- | --- |
| ![Digit reader GUI](screenshots/01-digit-reader.png) | ![Model comparison](screenshots/02-model-comparison.png) | ![Report view](screenshots/03-report.png) |

## Project files

- `number_Predicit_Project.ipynb` — Google Colab training and analysis file; open it in Colab.
- `mnist_train.csv .zip`, `mnist_test.csv .zip` — MNIST training and test data archives.
- `gui/` — Standalone browser app, model exports, and optional retraining script.
- `Unseen_Data_Confused_Model/` — Example digit images for testing model predictions.
- `screenshots/` — Screenshots of the GUI.
