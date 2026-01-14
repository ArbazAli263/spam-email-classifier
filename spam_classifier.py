import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("spam.csv")
print("Dataset:")
print(df)

# Input and output
X = df["text"]
y = df["label"]

# Convert text to numbers
vectorizer = CountVectorizer()
X_vector = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vector, y, test_size=0.3, random_state=1
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

# Test new email
new_email = ["Congratulations! You won a free ticket"]
new_email_vector = vectorizer.transform(new_email)
prediction = model.predict(new_email_vector)

print("\nNew Email:", new_email[0])
print("Prediction:", prediction[0])
