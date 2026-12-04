# MNIST Digit Recognition

A handwritten digit recognition mini-project using the MNIST dataset. It compares an Artificial Neural Network (ANN) with a Convolutional Neural Network (CNN) and provides a Streamlit app for trying digit images.

## Project results

Both models were evaluated on the same 10,000 MNIST test images:

| Model | Test accuracy |
|---|---:|
| ANN | 97.24% |
| CNN | 99.16% |

The CNN performed better on this MNIST test set. Results on uploaded photos can vary because real images may have different handwriting, lighting, and backgrounds.

## Features

- Upload an image of a handwritten digit.
- Use the camera option to capture a digit.
- Choose the ANN or CNN model in the app.
- View the predicted digit, model score, and processed 28 × 28 input.
- Train and evaluate the ANN and CNN on MNIST.

## Project files


digit-project/
├── app.py
├── ann_model.py
├── cnn_model.py
├── mnist_ann_model.keras
├── models/
│   └── mnist_cnn_model.keras
├── requirements.txt
└── README.md


The saved model files are needed to run the app. Keep them in these locations.

## Run the app on Windows

Open a terminal in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit will show a local address in the terminal. Open that address in your browser.

If you already created and activated the virtual environment, you only need:

```powershell
python -m streamlit run app.py
```

## Train the models

To train the ANN:

```powershell
python ann_model.py
```

To train the CNN and evaluate it against the ANN:

```powershell
python cnn_model.py
```

The CNN training script saves its model to `models/mnist_cnn_model.keras`. The ANN model is saved as `mnist_ann_model.keras`.

## Deploy

The app can be deployed using Streamlit Community Cloud. Upload the app, `requirements.txt`, and both saved model files to a GitHub repository. In Community Cloud, select that repository and set `app.py` as the app file.

## Notes

- The MNIST dataset contains grayscale images sized 28 × 28 pixels.
- The model’s score is not a guarantee that a prediction is correct.
- Real-world images may be harder to classify than MNIST test images, especially when the digit is small, faint, tilted, or on a patterned background.