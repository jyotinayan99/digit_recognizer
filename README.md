# Handwritten digit recognizer

This Python program recognizes one handwritten digit from 0 to 9. It trains
a small neural network and saves it so you can classify new images offline.

## Quick start

From the repository root in PowerShell with Python 3.13 installed, run

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe model.py train
```

Keras downloads MNIST on the first training run and caches it in your user
profile. You don't need to find or unpack any files. Training uses 60,000
images for five epochs, reports accuracy on 10,000 separate test images,
and writes `digits.keras` in the current directory. Running training again
starts from scratch and replaces that file. Use `train --epochs 1 --model quick.keras`
for a shorter run with a separate output file.

## Recognize your own digit

Draw a single digit with thick strokes on a plain, contrasting background.
Leave some space around it and save it as `digit.png`. Then run

```powershell
.venv\Scripts\python.exe model.py predict digit.png
```

Use `predict digit.png --model quick.keras` to select a different saved model.
Prediction needs only the image and the trained model. The program converts
the image to grayscale, makes the background dark, crops the digit and
centers it in a 28 × 28 frame. Photos with shadows, multiple digits and
unrelated objects can produce confident mistakes. The score is the model's
highest softmax output, not a guarantee of correctness.

## How it works

The network divides pixel values by 255 and flattens each image into 784
numbers. Two fully connected layers with 64 ReLU units each feed ten
softmax outputs, one per digit. Adam updates the weights in batches of 32
using sparse categorical cross-entropy with integer labels.

Run the tests with `.venv\Scripts\python.exe -m unittest -v`. They use
synthetic images and temporary files, so they work without downloading MNIST.
