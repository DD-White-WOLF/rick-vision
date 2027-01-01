# Rick Vision — Handwritten Digit Recognition

An artificial neural network application that
recognizes handwritten digits from 0 to 9.

## Features

- Multi-Layer Perceptron (MLP)
- Handwritten digit classification
- Custom image uploads
- Image preprocessing and normalization
- Confusion matrix and classification report
- Interactive Streamlit interface

## Technologies

- Python
- Scikit-learn
- NumPy
- Matplotlib
- Streamlit
- Pillow
- Joblib

## Neural Network Architecture

Input (64) → Hidden (64) → Hidden (32) → Output (10)

## Model Evaluation

![Confusion Matrix](confusion_matrix.png)

## Installation

```bash
pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

## Limitations

- Supports single-digit recognition.
- Trained on low-resolution 8x8 images.
- Accuracy may decrease on real-world photographs.

## Author

Durniber Debnath
