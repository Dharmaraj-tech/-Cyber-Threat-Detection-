

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd


data = {
    'text': [
        'selling stolen credit card information',
        'database leak for sale',
        'buy hacking tools cheap',
        'discussion about cybersecurity trends',
        'learning python programming basics',
        'how to secure web applications',
        'illegal drug trade discussion',
        'software development best practices'
    ],
    'label': [
        'threat', 'threat', 'threat',
        'normal', 'normal', 'normal',
        'threat', 'normal'
    ]
}

df = pd.DataFrame(data)


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['text'] = df['text'].apply(clean_text)



X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.25, random_state=42
)



vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


model = MultinomialNB()
model.fit(X_train_vec, y_train)


predictions = model.predict(X_test_vec)
print("\nModel Evaluation Report:\n")
print(classification_report(y_test, predictions))


while True:
    user_input = input("\nEnter text to analyze (or type 'exit'): ")
    if user_input.lower() == 'exit':
        break

    cleaned = clean_text(user_input)
    vec = vectorizer.transform([cleaned])
    result = model.predict(vec)[0]

    if result == 'threat':
        print("⚠️  Potential Cyber Threat Detected")
    else:
        print("✅  Normal / Benign Content")
