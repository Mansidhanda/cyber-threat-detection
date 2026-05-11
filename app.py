from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    features = [
        float(request.form["flow_duration"]),
        float(request.form["fwd_packets"]),
        float(request.form["bwd_packets"]),
        float(request.form["fwd_length"]),
        float(request.form["fwd_max"]),
        float(request.form["idle_mean"])
    ]

    prediction = model.predict([features])[0]
    probability = model.predict_proba([features])[0]

    if prediction == 0:
        result = "BENIGN NETWORK TRAFFIC"
        confidence = probability[0]
    else:
        result = "MALICIOUS CYBER ATTACK DETECTED"
        confidence = probability[1]

    return render_template(
        "result.html",
        prediction=result,
        confidence=round(confidence*100,2)
    )

if __name__ == "__main__":
    app.run(debug=True)