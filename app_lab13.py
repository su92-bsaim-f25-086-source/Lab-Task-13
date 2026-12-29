"""LAB 13: Flask app using the best saved model pipeline from Lab 13."""
# Same input form and prediction logic as Lab 12, but loads the best four-model comparison pipeline.
from pathlib import Path
from flask import Flask, request, render_template_string
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model_pipeline.joblib"
model = joblib.load(MODEL_PATH)
app = Flask(__name__)

HTML = """
<!doctype html><html><head><title>Titanic Predictor - Lab 13</title>
<style>body{font-family:Arial;max-width:720px;margin:35px auto;padding:20px;background:#f5f6fa}
main{background:white;padding:25px;border-radius:12px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
input,select{width:100%;padding:10px;margin-top:6px;box-sizing:border-box}
button{margin-top:18px;padding:12px 22px;background:#243b68;color:white;border:0;border-radius:6px}
.msg{padding:14px;margin-top:18px;background:#e8f2ff;border-radius:8px}.err{background:#ffe8e8}</style></head>
<body><main><h2>Titanic Survival Predictor</h2><p>Lab 13 - Best model pipeline</p>
<form method="post"><div class="grid">
<div>Passenger Class<select name="Pclass"><option>1</option><option>2</option><option selected>3</option></select></div>
<div>Sex<select name="Sex"><option>female</option><option>male</option></select></div>
<div>Age<input name="Age" type="number" min="0" max="100" step="0.1" required></div>
<div>SibSp<input name="SibSp" type="number" min="0" value="0" required></div>
<div>Parch<input name="Parch" type="number" min="0" value="0" required></div>
<div>Fare<input name="Fare" type="number" min="0" step="0.01" value="10" required></div>
<div>Embarked<select name="Embarked"><option>S</option><option>C</option><option>Q</option></select></div>
</div><button>Predict</button></form>
{% if result %}<div class="msg"><b>Prediction:</b> {{result}}</div>{% endif %}
{% if error %}<div class="msg err"><b>Error:</b> {{error}}</div>{% endif %}
</main></body></html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = {
                "Pclass": int(request.form["Pclass"]), "Sex": request.form["Sex"],
                "Age": float(request.form["Age"]), "SibSp": int(request.form["SibSp"]),
                "Parch": int(request.form["Parch"]), "Fare": float(request.form["Fare"]),
                "Embarked": request.form["Embarked"]
            }
            if row["Pclass"] not in [1, 2, 3] or min(row["Age"], row["Fare"], row["SibSp"], row["Parch"]) < 0:
                raise ValueError("Please enter valid non-negative values and passenger class 1, 2 or 3.")
            pred = int(model.predict(pd.DataFrame([row]))[0])
            result = "Likely survived (1)" if pred == 1 else "Likely did not survive (0)"
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc) or "Please complete all fields with valid values."
    return render_template_string(HTML, result=result, error=error)

if __name__ == "__main__":
    app.run(debug=True)
