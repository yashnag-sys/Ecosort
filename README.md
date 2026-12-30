# EcoSort – AI-Powered Waste Classification & Disposal Guide

A beginner-friendly Streamlit prototype that uses a Teachable Machine Keras
image model to classify an uploaded waste image.

## 1. Folder structure

Keep the two files exported from the **same Teachable Machine model** beside
`app.py`:

```text
EcoSort/
├── app.py
├── keras_model.h5       # Add your Teachable Machine Keras export
├── labels.txt           # Add the matching labels.txt export
├── requirements.txt
└── README.md
```

The ZIP includes the application code and setup guide. It does **not** include
a trained model: `keras_model.h5` and its matching `labels.txt` must be exported
from your team's Teachable Machine project and copied into this folder.

## 2. Recommended Python environment

Use Python 3.11 for this pinned TensorFlow setup. Open Command Prompt/PowerShell
inside the EcoSort folder and run:

```bash
py -3.11 -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\Scripts\activate.bat
```

Install packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check imports:

```bash
python -c "import streamlit, tensorflow, numpy, PIL; print('All imports successful')"
```

## 3. Add the trained model

In Teachable Machine, export the image project in **TensorFlow → Keras** format.
Copy the downloaded `keras_model.h5` and `labels.txt` into this EcoSort folder.
Do not rename a different file to `keras_model.h5`. The labels must come from
the exact same model export and remain in the same class order.

Example label file (only an illustration; use your actual exported labels):

```text
0 Plastic
1 Paper
2 Metal
3 Organic
```

## 4. Run the app

From the EcoSort folder, with the virtual environment activated:

```bash
streamlit run app.py
```

Streamlit normally opens the app at:

```text
http://localhost:8501
```

Upload a JPG, JPEG or PNG image and select **Classify waste**.

## 5. Test checklist

Test multiple clear images for each trained class:

- [ ] Plastic: prediction and disposal suggestion appear.
- [ ] Paper: prediction and disposal suggestion appear.
- [ ] Metal: prediction and disposal suggestion appear.
- [ ] Organic: prediction and disposal suggestion appear.
- [ ] JPG, JPEG and PNG uploads work.
- [ ] A low-confidence result shows a caution.
- [ ] An unrelated image is treated as an uncertain prediction, not a guaranteed result.

Record the image used, expected class, predicted class, confidence, and whether
the disposal guidance appeared correctly in your project report.

## 6. Common errors

### `Model not found` / missing file
Check that `keras_model.h5` is directly inside the EcoSort folder, beside
`app.py`. Check the spelling and Windows file extensions (avoid
`keras_model.h5.h5`).

### `Unable to synchronously open file` / invalid HDF5 file
The file may not be the actual Keras model export, may be incomplete, or may
have been renamed from another format. Re-export **TensorFlow → Keras** from
Teachable Machine and copy the new `keras_model.h5`. Do not rename a `.tflite`,
`.zip`, or browser download/error page to `.h5`.

### Labels count does not match model output
Copy the `labels.txt` exported with that exact model. Do not manually reorder
the labels; the order must match the model output.

### TensorFlow installation problem
Confirm that Python 3.11 is active:

```bash
python --version
```

Then install using the commands in section 2. Avoid mixing packages from a
different Python installation or virtual environment.

### Port 8501 is already in use
Run:

```bash
streamlit run app.py --server.port 8502
```

Then open `http://localhost:8502`.

## 7. How the prototype works

1. Streamlit accepts a JPG/JPEG/PNG upload.
2. Pillow converts the image to RGB and resizes it to 224 × 224.
3. The pixel values are scaled to the `[-1, 1]` range used by standard
   Teachable Machine image models.
4. TensorFlow loads `keras_model.h5` and predicts the class scores.
5. The highest-scoring label is displayed with its confidence and a category
   disposal suggestion.

**Important:** The preprocessing above is for the standard Teachable Machine
image-model Keras export. If your model was trained/exported with different
input settings, use those exact preprocessing settings.
