import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# Sample advertising dataset
data = {
    "age": [
        18, 22, 25, 30, 35, 40, 45, 50,
        20, 27, 32, 38, 42, 48, 55, 60,
        19, 24, 29, 34, 39, 44, 49, 54
    ],

    "time_spent": [
        5, 8, 10, 15, 20, 25, 30, 35,
        6, 12, 18, 22, 28, 32, 40, 45,
        7, 11, 16, 21, 26, 31, 36, 42
    ],

    "pages_viewed": [
        1, 2, 3, 5, 6, 8, 10, 12,
        2, 4, 5, 7, 9, 11, 13, 15,
        1, 3, 4, 6, 8, 10, 12, 14
    ],

    "previous_clicks": [
        0, 0, 1, 1, 2, 3, 4, 5,
        0, 1, 1, 2, 3, 4, 5, 6,
        0, 1, 2, 2, 3, 4, 5, 6
    ],

    "mobile_user": [
        1, 1, 0, 0, 1, 1, 0, 0,
        1, 0, 1, 0, 1, 0, 1, 0,
        1, 0, 1, 0, 1, 0, 1, 0
    ],

    "clicked": [
        1, 1, 1, 1, 1, 0, 0, 0,
        1, 1, 1, 1, 0, 0, 0, 0,
        1, 1, 1, 1, 0, 0, 0, 0
    ]
}


df = pd.DataFrame(data)


# Features and target
X = df.drop("clicked", axis=1)
y = df["clicked"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Train model
model.fit(X_train, y_train)


# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", accuracy)


# Save model
with open("model/ctr_model.pkl", "wb") as file:
    pickle.dump(model, file)


print("Model saved successfully!")