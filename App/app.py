from flask import Flask, render_template, request
import joblib
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)

model_path = os.path.join(
    BASE_DIR,
    "..",
    "Models",
    "customer_segmentation_model.pkl"
)

model = joblib.load(model_path)

@app.route("/", methods=["GET", "POST"])
def index():
    segment = None

    if request.method == "POST":
        income = float(request.form["income"])
        score = float(request.form["score"])

        data = np.array([[income, score]])
        segment = int(model.predict(data)[0])

    return render_template("index.html", segment=segment)

if __name__ == "__main__":
    app.run(debug=True)
