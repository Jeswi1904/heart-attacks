import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from taipy.gui import Gui

# Load dataset
df = pd.read_csv(r"C:\Users\jarup\Downloads\heart_failure_clinical_records_dataset.csv")

# Features and target
X = df.drop("DEATH_EVENT", axis=1)
y = df["DEATH_EVENT"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))

# Prediction function
def predict(state):

    features = np.array([[state.age, state.anaemia, state.cpk, state.diabetes,
                          state.ejection_fraction, state.high_bp, state.platelets,
                          state.serum_creatinine, state.serum_sodium, state.sex,
                          state.smoking, state.time]])

    result = model.predict(features)

    if result[0] == 0:
        state.result = "Patient likely to survive"
    else:
        state.result = "High risk of death"


# Default input values
age = 60
anaemia = 0
cpk = 582
diabetes = 0
ejection_fraction = 38
high_bp = 1
platelets = 265000
serum_creatinine = 1.9
serum_sodium = 130
sex = 1
smoking = 0
time = 4

result = ""

# GUI Layout
page = """
# ❤️ Heart Failure Prediction Dashboard

## Enter Patient Details

Age  
<|{age}|number|>

Anaemia (0 = No, 1 = Yes)  
<|{anaemia}|number|>

Creatinine Phosphokinase  
<|{cpk}|number|>

Diabetes (0 = No, 1 = Yes)  
<|{diabetes}|number|>

Ejection Fraction  
<|{ejection_fraction}|number|>

High Blood Pressure (0 = No, 1 = Yes)  
<|{high_bp}|number|>

Platelets  
<|{platelets}|number|>

Serum Creatinine  
<|{serum_creatinine}|number|>

Serum Sodium  
<|{serum_sodium}|number|>

Sex (0 = Female, 1 = Male)  
<|{sex}|number|>

Smoking (0 = No, 1 = Yes)  
<|{smoking}|number|>

Time  
<|{time}|number|>

<|Predict|button|on_action=predict|>

---

## Prediction Result
<|{result}|text|>

---

## Model Accuracy
<|{accuracy}|text|>
"""

Gui(page).run()