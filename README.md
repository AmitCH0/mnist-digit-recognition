# MNIST Handwritten Digit Recognition


Quickstart:
1. Create & activate virtual environment (recommended):
- Windows: `python -m venv venv && venv\Scripts\activate`
- Linux/Mac : `python -m venv venv && source venv/bin/activate`
2. Install dependencies:
`pip install -r requirements.txt`
3. Train model:
`python src/train.py`
- Trained models saved to `models/` and training curves to `docs/`.
4. Run Streamlit demo:
`streamlit run src/streamlit_app.py`
5. Predict single image:
`python src/predict.py path/to/image.png`


Notes:
- The code uses Keras' built-in MNIST dataset so no manual download required.
- Keep `models/` in `.gitignore` to avoid pushing large binary model files to GitHub









# MNIST Handwritten Digit Recognition — Ready-to-Use Project

This document contains a ready-to-use set of files you can paste into your VS Code project folder `mnist-digit-recognition`.

**Project structure (recommended)**

```
mnist-digit-recognition/
├─ notebooks/
│  └─ explore_mnist.py
├─ src/
│  ├─ train.py
│  ├─ predict.py
│  ├─ streamlit_app.py
│  └─ utils.py
├─ models/        # (gitignored) saved models placed here after training
├─ docs/          # training plots, confusion matrix saved here
├─ requirements.txt
├─ .gitignore
└─ README.md
```

---

## File: `requirements.txt`

```
tensorflow>=2.8
numpy
matplotlib
scikit-learn
pillow
opencv-python
streamlit
```

---

## File: `.gitignore`

```
venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
models/
*.h5
*.tflite
.DS_Store
.env
```

---

## File: `README.md`

```
# MNIST Handwritten Digit Recognition

Quickstart:
1. Create & activate virtual environment (recommended):
   - Windows: `python -m venv venv && venv\Scripts\activate`
   - Linux/Mac : `python -m venv venv && source venv/bin/activate`
2. Install dependencies:
   `pip install -r requirements.txt`
3. Train model:
   `python src/train.py`
   - Trained models saved to `models/` and training curves to `docs/`.
4. Run Streamlit demo:
   `streamlit run src/streamlit_app.py`
5. Predict single image:
   `python src/predict.py path/to/image.png`

Notes:
- The code uses Keras' built-in MNIST dataset so no manual download required.
- Keep `models/` in `.gitignore` to avoid pushing large binary model files to GitHub.
```

---

## File: `notebooks/explore_mnist.py`

```python
# Simple script to explore sample images from MNIST
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

(x_train,y_train),(x_test,y_test) = mnist.load_data()

fig, axes = plt.subplots(2,5, figsize=(10,5))
for i in range(10):
    ax = axes[i//5, i%5]
    idx = (y_train == i).nonzero()[0][0]
    ax.imshow(x_train[idx], cmap='gray')
    ax.set_title(f"Digit: {i}")
    ax.axis('off')
plt.tight_layout()
plt.show()
```

---

## File: `src/train.py`

```python
# src/train.py
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_model(input_shape=(28,28,1), num_classes=10):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Dropout(0.25),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def plot_history(history, outdir):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend(); plt.title('Loss')
    plt.subplot(1,2,2)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.legend(); plt.title('Accuracy')
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, 'training_curves.png'))
    plt.close()


def main():
    # configuration
    BATCH_SIZE = 128
    EPOCHS = 20
    USE_AUG = True
    MODEL_DIR = 'models'
    PLOT_DIR = 'docs'

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # preprocess
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(-1,28,28,1)
    x_test = x_test.reshape(-1,28,28,1)
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    model = build_model()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=3),
        ModelCheckpoint(os.path.join(MODEL_DIR, 'mnist_cnn.h5'), save_best_only=True)
    ]

    if USE_AUG:
        datagen = ImageDataGenerator(rotation_range=10, width_shift_range=0.1, height_shift_range=0.1)
        datagen.fit(x_train)
        history = model.fit(datagen.flow(x_train, y_train_cat, batch_size=BATCH_SIZE),
                            epochs=EPOCHS,
                            validation_data=(x_test, y_test_cat),
                            callbacks=callbacks)
    else:
        history = model.fit(x_train, y_train_cat,
                            batch_size=BATCH_SIZE,
                            epochs=EPOCHS,
                            validation_split=0.1,
                            callbacks=callbacks)

    # save final model copy and plot training curves
    model.save(os.path.join(MODEL_DIR, 'mnist_cnn_final.h5'))
    plot_history(history, PLOT_DIR)

    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")


if __name__ == '__main__':
    main()
```

---

## File: `src/predict.py`

```python
# src/predict.py
import os
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join('models', 'mnist_cnn.h5')


def preprocess_image(image_path):
    img = Image.open(image_path).convert('L')  # grayscale
    arr = np.array(img)
    # if background is white and digit is dark, invert to match MNIST (light on dark)
    if arr.mean() > 127:
        img = ImageOps.invert(img)
    img = img.resize((28,28), Image.ANTIALIAS)
    arr = np.array(img).astype('float32') / 255.0
    arr = arr.reshape(1,28,28,1)
    return arr


def predict_image(image_path, model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train model first using src/train.py")
    model = load_model(model_path)
    x = preprocess_image(image_path)
    preds = model.predict(x)
    return int(preds.argmax()), float(preds.max()), preds


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='path to image file to predict')
    parser.add_argument('--model', default=MODEL_PATH, help='path to .h5 model file')
    args = parser.parse_args()
    pred, prob, raw = predict_image(args.image, args.model)
    print(f"Predicted: {pred} (prob={prob:.4f})")
```

---

## File: `src/streamlit_app.py`

```python
# src/streamlit_app.py
import streamlit as st
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model
import os

st.set_page_config(page_title='MNIST Digit Classifier')
st.title("MNIST Digit Classifier")
st.write("Upload a handwritten digit image (png/jpg). The app resizes it to 28x28 and predicts the digit.")

MODEL_PATH = os.path.join('models', 'mnist_cnn.h5')

@st.cache_resource
def load_model_cached():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at {MODEL_PATH}. Run `python src/train.py` first.")
        st.stop()
    return load_model(MODEL_PATH)

model = load_model_cached()

uploaded = st.file_uploader("Choose an image...", type=['png','jpg','jpeg'])
if uploaded is not None:
    img = Image.open(uploaded).convert('L')
    st.image(img, caption='Uploaded Image', use_column_width=True)
    arr = np.array(img)
    if arr.mean() > 127:
        img = ImageOps.invert(img)
    img = img.resize((28,28))
    x = np.array(img).astype('float32') / 255.0
    x = x.reshape(1,28,28,1)
    preds = model.predict(x)
    pred = preds.argmax()
    prob = preds.max()
    st.write(f"Predicted digit: **{int(pred)}** with probability **{prob:.3f}**")
    st.bar_chart(preds[0])
else:
    st.info("Upload an image of a handwritten digit (ideally black digit on white background).")
```

---

## File: `src/utils.py` (optional helpers)

```python
# src/utils.py
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import os


def save_confusion_matrix(y_true, y_pred, outpath='docs/confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    plt.savefig(outpath)
    plt.close()
```

---

# How to use these files (quick)

1. Paste the files into your VS Code project following the structure above.
2. Create & activate a virtual environment, then install dependencies: `pip install -r requirements.txt`.
3. Train the model: `python src/train.py` (this will create `models/mnist_cnn.h5`).
4. Test single-image prediction: `python src/predict.py path/to/sample.png`.
5. Run the demo UI: `streamlit run src/streamlit_app.py`.
6. Track progress in Git:

   * `git add .` `git commit -m "Initial project files"` `git push`.

---

If you want, I can:

* convert `notebooks/explore_mnist.py` into a proper `.ipynb` and provide it as a file you can open in Jupyter, or
* create a sample small dataset (handwritten samples) and show how to evaluate the model on it, or
* add a Github Actions workflow that runs lint/tests on pushes.
