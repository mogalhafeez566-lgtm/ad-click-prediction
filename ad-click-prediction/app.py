from flask import Flask, render_template, request
import pickle

app = Flask(__name__)


# Load trained model
with open("model/ctr_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    time_spent = int(request.form["time_spent"])
    pages_viewed = int(request.form["pages_viewed"])
    previous_clicks = int(request.form["previous_clicks"])
    mobile_user = int(request.form["mobile_user"])

    user_data = [[
        age,
        time_spent,
        pages_viewed,
        previous_clicks,
        mobile_user
    ]]

    prediction = model.predict(user_data)[0]

    probability = model.predict_proba(user_data)[0][1]

    if prediction == 1:
        result = "🖱️ Likely to Click"
    else:
        result = "❌ Unlikely to Click"

    return render_template(
        "index.html",
        prediction=result,
        probability=round(probability * 100, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)