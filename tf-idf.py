import zipfile
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

zip_path = "/content/drive/MyDrive/NLP Lab /archive.zip"
extract_path = "/content/spam_data"
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

data = pd.read_csv('/content/spam_data/spam.csv', encoding='latin-1')
data = data[['v1', 'v2']]
data.columns = ['label', 'text']
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

X = data['text']
y = data['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

svm_model = SVC(kernel='linear')
svm_model.fit(X_train_tfidf, y_train)

lr_model = LogisticRegression()
lr_model.fit(X_train_tfidf, y_train)

nb_pred = nb_model.predict(X_test_tfidf)
svm_pred = svm_model.predict(X_test_tfidf)
lr_pred = lr_model.predict(X_test_tfidf)

def predict_message(model, vectorizer, message):
    message_tfidf = vectorizer.transform([message])
    prediction = model.predict(message_tfidf)[0]
    return "Spam" if prediction == 1 else "Ham"

sample_messages = [
    "Congratulations! You have won a free lottery ticket",
    "Hey, are we meeting today?",
    "Claim your free prize now!!!",
    "Please call me when you arrive"
]

print("---- Naive Bayes Predictions ----")
for msg in sample_messages:
    print(msg, " -> ", predict_message(nb_model, vectorizer, msg))

print("\n---- SVM Predictions ----")
for msg in sample_messages:
    print(msg, " -> ", predict_message(svm_model, vectorizer, msg))

print("\n---- Logistic Regression Predictions ----")
for msg in sample_messages:
    print(msg, " -> ", predict_message(lr_model, vectorizer, msg))

def show_predictions(model, X_test, y_test, preds, n=10):
    results = pd.DataFrame({
        "Text": X_test.values[:n],
        "Actual": y_test.values[:n],
        "Predicted": preds[:n]
    })
    results["Actual"] = results["Actual"].map({0: "Ham", 1: "Spam"})
    results["Predicted"] = results["Predicted"].map({0: "Ham", 1: "Spam"})
    return results

print("Naive Bayes Predictions:")
display(show_predictions(nb_model, X_test, y_test, nb_pred))

print("SVM Predictions:")
display(show_predictions(svm_model, X_test, y_test, svm_pred))

print("Logistic Regression Predictions:")
display(show_predictions(lr_model, X_test, y_test, lr_pred))

print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))

print("\nNaive Bayes Report:\n", classification_report(y_test, nb_pred))
print("\nSVM Report:\n", classification_report(y_test, svm_pred))
print("\nLogistic Regression Report:\n", classification_report(y_test, lr_pred))