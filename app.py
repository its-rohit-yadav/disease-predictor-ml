from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# load model
model = pickle.load(open("model/model.pkl", "rb"))
encoder = pickle.load(open("model/encoder.pkl", "rb"))

# ✅ load correct feature list
symptoms = pickle.load(open("model/features.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html", symptoms=symptoms)

@app.route("/predict", methods=["POST"])
def predict():
    input_data = [0] * len(symptoms)

    for i, symptom in enumerate(symptoms):
        if symptom in request.form:
            input_data[i] = 1

    prediction = model.predict([input_data])[0]
    prediction = encoder.inverse_transform([prediction])[0]

    return render_template("index.html", symptoms=symptoms, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)