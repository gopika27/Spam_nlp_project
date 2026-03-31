import pickle

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Prediction function
def predict_message(msg):
    msg = msg.lower()
    msg = "".join([c for c in msg if c.isalnum() or c.isspace()])
    
    vector = vectorizer.transform([msg])
    result = model.predict(vector)
    
    return result[0]

# Test manually
while True:
    user_input = input("Enter a message: ")
    
    if user_input == "exit":
        break
    
    print("Prediction:", predict_message(user_input))