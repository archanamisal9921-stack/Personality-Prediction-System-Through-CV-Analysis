import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
import pickle

# -----------------------------
# 1. Create small sample dataset
# -----------------------------
data = {
    "resume_text": [
        "I love working with people and managing teams.",
        "I prefer working alone on complex tasks.",
        "I enjoy creative ideas and exploring new concepts.",
        "I stay organized and finish tasks on time.",
        "I remain calm in stressful situations and handle pressure well."
    ],

    # Fake sample personality values (0–1 scale)
    "openness": [0.9, 0.4, 0.95, 0.6, 0.7],
    "conscientiousness": [0.6, 0.9, 0.5, 0.95, 0.7],
    "extraversion": [0.95, 0.3, 0.7, 0.4, 0.5],
    "agreeableness": [0.8, 0.7, 0.9, 0.6, 0.85],
    "emotional_stability": [0.5, 0.8, 0.4, 0.7, 0.95]
}

df = pd.DataFrame(data)

# -----------------------------
# 2. Train vectorizer
# -----------------------------
vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df["resume_text"])

# -----------------------------
# 3. Train model
# -----------------------------
y = df[["openness", "conscientiousness", "extraversion", "agreeableness", "emotional_stability"]]

model = LinearRegression()
model.fit(X, y)

# -----------------------------
# 4. Save model + vectorizer
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("model.pkl and vectorizer.pkl created successfully!")
