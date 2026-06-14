import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# load dataset

data = pd.read_csv(
    "dataset/student_data.csv"
)


# input columns

x = data[
    [
        "attendance",
        "study_hours",
        "previous_marks",
        "assignment_score"
    ]
]


# output column

y = data["result"]



# splitting

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


# model

model = RandomForestClassifier(
    n_estimators=100
)


model.fit(
    x_train,
    y_train
)



prediction = model.predict(
    x_test
)


accuracy = accuracy_score(
    y_test,
    prediction
)



print(
    "Accuracy:",
    accuracy*100
)



# create model folder

os.makedirs(
    "model",
    exist_ok=True
)



# save model

pickle.dump(
    model,
    open(
        "model/student_model.pkl",
        "wb"
    )
)


print(
    "Model saved successfully"
)