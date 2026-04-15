import pandas as pd
import pickle
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

print("Loading datasets...")
# Load data
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true])
data = data.sample(frac=1) # Shuffle

# Combine title and text for rich features
data["content"] = data["title"] + " " + data["text"]

X = data["content"]
y = data["label"]

print("Splitting and Vectorizing...")
# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorize
vectorizer = TfidfVectorizer(stop_words='english', max_features=50000)
X_train_vec = vectorizer.fit_transform(X_train)

# --- 1. Random Forest ---
print("Training Model 1/3: Random Forest Classifier (this may take a minute)...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_vec, y_train)

# --- 2. Logistic Regression ---
print("Training Model 2/3: Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)

# --- 3. Naive Bayes ---
print("Training Model 3/3: Multinomial Naive Bayes...")
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)

from sklearn.metrics import accuracy_score

print("Evaluating Models on Test Data...")
X_test_vec = vectorizer.transform(X_test)

rf_acc = accuracy_score(y_test, rf_model.predict(X_test_vec))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test_vec))
nb_acc = accuracy_score(y_test, nb_model.predict(X_test_vec))

print(f"Random Forest Accuracy: {rf_acc:.4f}")
print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
print(f"Naive Bayes Accuracy: {nb_acc:.4f}")

metrics = {
    "rf_accuracy": rf_acc,
    "lr_accuracy": lr_acc,
    "nb_accuracy": nb_acc
}

print("All models trained successfully. Saving to disk...")

# Save all models and metrics
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(rf_model, open("rf_model.pkl", "wb"))
pickle.dump(lr_model, open("lr_model.pkl", "wb"))
pickle.dump(nb_model, open("nb_model.pkl", "wb"))
pickle.dump(metrics, open("metrics.pkl", "wb"))

print("Training complete! 3 models, vectorizer, and metrics saved as .pkl files.")