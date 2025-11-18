import PyPDF2
import docx

def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text()
    return text

def extract_text_from_docx(file_path):
    doc = docx.Document(file_path)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

nltk.download('stopwords')

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stopwords.words('english')]
    ps = PorterStemmer()
    tokens = [ps.stem(t) for t in tokens]
    return " ".join(tokens)
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pickle

def train_model():
    df = pd.read_csv("dataset.csv")

    X = df['resume_text']
    y = df[['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'emotional_stability']]

    X = X.apply(preprocess)

    vectorizer = TfidfVectorizer(max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    model = LinearRegression()
    model.fit(X_vec, y)

    # Save model
    pickle.dump(model, open("model.pkl", "wb"))
    pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

    print("Model trained and saved!")
def predict_personality(text):
    text = preprocess(text)
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]

    traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Emotional Stability']

    results = {}
    for t, value in zip(traits, prediction):
        results[t] = round(value, 2)

    return results
if __name__ == "__main__":
    file = input("Enter resume file path: ")

    if file.endswith(".pdf"):
        text = extract_text_from_pdf("C:/Users/shree/OneDrive/Documents/Sandesh Devale resume.pdf")
    elif file.endswith(".docx"):
        text = extract_text_from_docx("C:/Users/shree/OneDrive/Documents/Sandesh Devale resume.docx")
    else:
        print("Unsupported file type")
        exit()

    result = predict_personality(text)
    print("\nPredicted Personality Traits:")
    for k, v in result.items():
        print(f"{k}: {v}")
