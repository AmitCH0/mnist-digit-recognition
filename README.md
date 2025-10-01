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
