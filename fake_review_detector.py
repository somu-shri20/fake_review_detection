# This code creates a sample dataset of product reviews labeled as 'genuine' or 'fake'.
import pandas as pd

data = {
    'review': [
        "This product is amazing! Highly recommend.",
        "Worst purchase ever. Do not buy!",
        "Excellent quality and fast delivery.",
        "Buy now! Limited offer! Click here!",
        "Totally worth the price.",
        "Fake product. Waste of money.",
        "Best thing I’ve bought this year.",
        "Get rich quick with this item!",
        "Very satisfied with the service.",
        "Scam alert! Don’t fall for it!"
    ],
    'label': [
        'genuine', 'genuine', 'genuine', 'fake', 'genuine',
        'fake', 'genuine', 'fake', 'genuine', 'fake'
    ]
}

df = pd.DataFrame(data)
df.to_csv('sample_reviews.csv', index=False)
print("Sample review dataset created and saved to 'sample_reviews.csv'.")

import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def preprocess(text):
    return ' '.join([word.lower() for word in text.split() if word.lower() not in stop_words])

#This code trains a fake review detection model using the sample dataset created above.

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load data
df = pd.read_csv('sample_reviews.csv')
df['cleaned'] = df['review'].apply(preprocess)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['cleaned'])
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# This code defines a function to classify new product rviews as 'genuine' or 'fake' using the trained model.
def classify_review(text):
    cleaned = preprocess(text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    print(f"Review: {text}\nPrediction: {prediction.upper()}")

# Example
classify_review("This is the best product I’ve ever used!")
classify_review("Click here to win a free iPhone!")
