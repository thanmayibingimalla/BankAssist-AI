
import joblib
from datasets import load_dataset

# Load trained model
model = joblib.load("banking_intent_model.pkl")

# Load Banking77 intent names
dataset = load_dataset("PolyAI/banking77")
intent_names = dataset["train"].features["label"].names

print("BANKING AI INTENT TESTER")
print("------------------------")

while True:
    question = input("\nEnter customer question (or type exit): ")

    if question.strip().lower() == "exit":
        break

    prediction = int(model.predict([question])[0])

    print("Predicted Banking Intent:", intent_names[prediction])
