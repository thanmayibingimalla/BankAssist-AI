 
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("Loading Banking77 dataset...")

# Download dataset
dataset = load_dataset("PolyAI/banking77")

# Get training and testing data
train_data = dataset["train"]
test_data = dataset["test"]

X_train = train_data["text"]
y_train = train_data["label"]

X_test = test_data["text"]
y_test = test_data["label"]

print("Dataset loaded successfully!")

# Create AI classification model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=30000,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

print("Training AI model...")

# Train model
model.fit(X_train, y_train)

print("Training completed!")

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Detailed evaluation
print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    target_names=dataset["train"].features["label"].names
))

# Save trained model
joblib.dump(model, "banking_intent_model.pkl")

print("\nModel saved successfully!")
print("File: banking_intent_model.pkl")
