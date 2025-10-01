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
