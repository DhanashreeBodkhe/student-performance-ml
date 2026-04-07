import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Example input: G1, G2, studytime, failures, absences
input_data = [[10, 12, 2, 0, 4]]

prediction = model.predict(input_data)

print("Predicted Final Score (G3):", prediction[0])