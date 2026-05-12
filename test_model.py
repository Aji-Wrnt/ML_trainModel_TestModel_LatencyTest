import pandas as pd
import joblib

model = joblib.load("saved_model.pkl")

columns = [
    'age',
    'sex',
    'cp',
    'trestbps',
    'chol',
    'fbs',
    'restecg',
    'thalach',
    'exang',
    'oldpeak',
    'slope',
    'ca',
    'thal'
]

def test_prediction_shape():

    sample_data = pd.DataFrame(
        [[63,1,3,145,233,1,0,150,0,2.3,0,0,1]],
        columns=columns
    )

    prediction = model.predict(sample_data)

    assert len(prediction) == 1


def test_prediction_value():

    sample_data = pd.DataFrame(
        [[63,1,3,145,233,1,0,150,0,2.3,0,0,1]],
        columns=columns
    )

    prediction = model.predict(sample_data)

    assert prediction[0] in [0,1]