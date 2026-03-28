# Diagnostic AI Model

A diabetes prediction web application built with FastAPI and a machine learning model trained using scikit-learn.

## Project Structure

- `app.py` - FastAPI backend with prediction endpoint.
- `diabetes_model.py` - Training script to generate the model and scaler.
- `diabetes.csv` - Dataset used for training.
- `diabetes_model.pkl` - Serialized trained model and scaler.
- `index.html` - Frontend form/UI for prediction.
- `requirements.txt` - Python dependencies.

## Features

- Trains a `RandomForestClassifier` on the diabetes dataset.
- Uses `StandardScaler` for feature scaling.
- Serves a browser UI from FastAPI.
- Provides a `/predict` API endpoint returning `Diabetic` or `Not Diabetic`.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Retrain and regenerate the model file:

```bash
python diabetes_model.py
```

4. Run the FastAPI app:

```bash
uvicorn app:app --reload
```

5. Open in browser:

- http://127.0.0.1:8000

## API

### POST `/predict`

Example request body:

```json
{
  "pregnancies": 2,
  "glucose": 120,
  "blood_pressure": 70,
  "skin_thickness": 20,
  "insulin": 79,
  "bmi": 25.0,
  "diabetes_pedigree": 0.5,
  "age": 33
}
```

Example response:

```json
{
  "prediction": "Not Diabetic"
}
```

## Notes

- CORS is enabled for all origins in `app.py`.
- Keep `diabetes_model.pkl` in the project root for runtime predictions.
