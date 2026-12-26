# PixelSense — CIFAR-10 Image Classifier

A web app where you upload any image and a **Convolutional Neural Network (CNN)** tells you
which of the 10 CIFAR-10 classes it belongs to:

✈️ airplane · 🚗 automobile · 🐦 bird · 🐱 cat · 🦌 deer · 🐶 dog · 🐸 frog · 🐴 horse · 🚢 ship · 🚚 truck

Built from the `CNN_for_CIFAR10.ipynb` notebook (kept in `notebooks/` for reference).

```
cifar10-image-classifier/
├── app.py              ← Flask backend (one prediction route)
├── train.py            ← trains the CNN and saves it into model/
├── model_def.py        ← the CNN class + the 10 class names
├── model/              ← trained model goes here (created by train.py)
├── templates/index.html
├── static/style.css
├── static/script.js
├── static/samples/     ← one test image per class (created by train.py)
├── notebooks/
│   └── original_CNN_for_CIFAR10.ipynb   ← your original notebook
├── data/               ← CIFAR-10 dataset goes here
└── requirements.txt
```

## Run it

Open a terminal **inside this folder** (`dir` should show `app.py`).

```bash
# 1. install libraries (skip torch if it's already installed)
pip install -r requirements.txt

# 2. train the model (only once)
python train.py

# 3. start the website
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

### About step 2 (training)

- **Save a 170 MB download:** if you already ran the notebook, copy the notebook's `data` folder
  (the one containing `cifar-10-batches-py`) into this project's `data` folder.
  Otherwise CIFAR-10 is downloaded automatically the first time.
- It trains for 15 epochs and keeps the epoch with the best test accuracy.
  On a laptop CPU each epoch takes roughly 1–2 minutes. For a quicker run: `python train.py --epochs 8`
- It prints the test accuracy for every epoch, then the accuracy for each class.
- It saves `model/cnn_model.pt`, `model/metrics.json` and 10 sample images in `static/samples/`.

## Using the website

- **Drag & drop** an image, **click** to browse, or **paste** one with Ctrl + V
- Or click one of the 10 **sample images** from the CIFAR-10 test set
- You get the predicted class, the confidence, and a probability bar for all 10 classes
- "What the model actually sees" shows your image shrunk to 32 × 32 pixels, the size of the training images
- "The 10 things it knows" shows the model's test accuracy for each class
- "Recent" keeps your last 12 images. Click one to see its result again

**Tip for your demo:** the model works best on photos where one object fills most of the frame,
like a car, a dog or a ship. It only knows these 10 classes, so a photo of a person or a laptop will
still be forced into one of them. The website warns you when the confidence is below 50%.

## How it works

1. **Resize:** the photo is centre-cropped to a square and resized to 32 × 32 × 3, then normalised
   exactly like in the notebook: `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`
2. **Convolution:** 3 blocks of Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2 (32 → 64 → 128 filters), 32×32 → 4×4
3. **Fully connected:** 4·4·128 = 2048 → 256 → 10
4. **Softmax:** turns the 10 scores into probabilities

API:
```
POST /predict   (multipart form, field "image")
→ {"prediction": "dog", "confidence": 87.4, "low_confidence": false,
   "probabilities": [{"label": "dog", "prob": 87.4}, {"label": "cat", "prob": 9.1}, ...]}
```

## Changes from the notebook (and why)

In the notebook, the training loss fell to **0.11** while test accuracy was only **74.71%**.
That gap means the model was **overfitting**: it memorised the training images instead of learning general features.
These changes target that:

| Notebook | This project | Why |
|---|---|---|
| No data augmentation | Random crop (4 px padding) + random horizontal flip | Each epoch sees slightly different pictures, so memorising is harder |
| No normalisation inside the network | BatchNorm after each convolution | Faster, more stable training |
| No dropout | Dropout (0.5 and 0.3) before the FC layers | Stops the FC layers relying on a few neurons |
| Fixed learning rate, 10 epochs | Cosine learning-rate decay, 15 epochs, best epoch kept | Smaller steps at the end give a better final model |
| Model not saved | Saved to `model/cnn_model.pt` | So the web app can load it |

The layer sizes (32/64/128 filters, 3×3 kernels, 2×2 pooling, 2048 → 256 → 10) are the same as the notebook.

## Limitations

- CIFAR-10 images are only 32 × 32 pixels, so fine details in big photos are lost.
- Only 10 classes. Anything else gets the closest of the 10.
- Cats vs dogs, and automobiles vs trucks, are the most common mix-ups (check the per-class accuracy).
