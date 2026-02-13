

import pandas as pd
import nltk
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


nltk.download('stopwords')
from nltk.corpus import stopwords

print("Loading dataset...")
df = pd.read_csv(r"C:\Users\ashwi\OneDrive\Desktop\projects\movie\IMDB Dataset.csv")


df.columns = ["review", "sentiment"]

df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})


stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

print("Cleaning text...")
df["review"] = df["review"].apply(clean_text)


X_train, X_test, y_train, y_test = train_test_split(
    df["review"],
    df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"]
)

print("Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=10000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)


y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n===== MODEL RESULTS =====")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("F1 Score:", round(f1, 3))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


while True:
    review = input("\nEnter a movie review (or type 'exit'): ")

    if review.lower() == "exit":
        break

    review_clean = clean_text(review)
    review_vec = vectorizer.transform([review_clean])
    prediction = model.predict(review_vec)[0]

    if prediction == 1:
        print("✅ Sentiment: POSITIVE")
    else:
        print("❌ Sentiment: NEGATIVE")
