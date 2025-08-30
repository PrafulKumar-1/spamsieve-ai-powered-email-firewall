import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Download necessary NLTK resources (only needed once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# 1. Synthetic Data Generation
data = {
    'subject': [
        "Free iPhone 14!",
        "Meeting Reminder",
        "Urgent: Claim your prize!",
        "Project Update",
        "Limited Time Offer",
        "Re: Your application",
        "Congratulations! You've won!",
        "Team Lunch",
        "Secure your account now!",
        "Weekend Getaway Ideas"
    ],
    'body': [
        "Click here to claim your free iPhone 14. Limited stock!",
        "Reminder: Meeting at 2 PM tomorrow in conference room A.",
        "You've won a lottery! Click here to claim your prize immediately.",
        "Please review the attached project update document.",
        "Limited time offer: 50% off on all items. Shop now!",
        "Regarding your application for the software engineer position...",
        "Congratulations! You've won a free vacation. Claim it now!",
        "Let's plan a team lunch next week. Any suggestions?",
        "Your account has been flagged. Secure it immediately to prevent unauthorized access.",
        "Looking for weekend getaway ideas? Check out our latest blog post."
    ],
    'sender': [
        "offers@example.com",
        "john.doe@company.com",
        "lottery@winner.com",
        "jane.smith@company.com",
        "sales@discount.com",
        "hr@company.com",
        "rewards@vacation.com",
        "alice.brown@company.com",
        "security@bank.com",
        "travel@explore.com"
    ],
    'is_spam': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 for spam, 0 for not spam
}

df = pd.DataFrame(data)

# 2. Feature Engineering
# Combining subject and body for content analysis
df['text'] = df['subject'] + ' ' + df['body']

# Extracting domain from sender email
df['sender_domain'] = df['sender'].apply(lambda x: x.split('@')[1])

# Creating a feature for the length of the email text
df['text_length'] = df['text'].apply(len)

# 3. Text Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if not w in stop_words and w.isalnum()]
    return " ".join(tokens)

df['processed_text'] = df['text'].apply(preprocess_text)

# 4. Feature Extraction
tfidf_vectorizer = TfidfVectorizer(max_features=100)  # Limiting features for simplicity
X_text = tfidf_vectorizer.fit_transform(df['processed_text']).toarray()

# One-hot encode sender domain (using pandas get_dummies for simplicity)
X_domain = pd.get_dummies(df['sender_domain'], prefix='domain', drop_first=True).values

# Combining text features and metadata features
X_metadata = df[['text_length']].values
X = np.concatenate((X_text, X_domain, X_metadata), axis=1)

y = df['is_spam'].values

# 5. Model Training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

# 6. Model Evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print(classification_report(y_test, y_pred))