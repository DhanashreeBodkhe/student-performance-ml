from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    g1 = float(request.form['G1'])
    g2 = float(request.form['G2'])
    studytime = float(request.form['studytime'])
    failures = float(request.form['failures'])
    absences = float(request.form['absences'])

    data = [[g1, g2, studytime, failures, absences]]

    prediction = model.predict(data)

    return render_template(
        'index.html',
        prediction_text=f"Predicted Final Score (G3): {prediction[0]:.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)