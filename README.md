🧠 Personality Prediction from Resume using NLP & Machine Learning

This project predicts a candidate’s personality type from their resume/CV by analyzing the text using Natural Language Processing (NLP) and a trained Machine Learning model.
It helps HR teams, recruiters, or career-guidance systems get a quick personality understanding from resume content.

⭐ Key Features

📄 Accepts PDF and DOCX resume files

🔍 Automatic text extraction

🧹 Text cleaning & preprocessing using NLTK

🧠 ML model prediction using model.pkl

⚡ Fast & accurate results

💡 Simple, user-friendly command-line interface


🛠️ Tech Stack

Python

NLTK

Scikit-learn

PyPDF2

python-docx

Pandas

NumPy

TF-IDF Vectorizer

📂 Project Structure
project-folder/
│── personalitypredict.py       # Main program
│── model.pkl                   # Trained ML model
│── vectorizer.pkl              # TF-IDF vectorizer
│── requirements.txt            # Dependencies
│── README.md                   # Documentation
└── sample-resume/              # Optional sample resumes

🚀 How to Use
1️⃣ Install Requirements
pip install -r requirements.txt

2️⃣ Run the Application
python personalitypredict.py

3️⃣ Enter Resume File Path

Example:

C:/Users/YourName/Documents/resume.pdf

4️⃣ Get Personality Prediction

The system processes the resume text and displays a personality such as:

Extrovert

Introvert

Ambivert

Thinker

Doer

📊 Model Details

The ML model is trained using:

TF-IDF vectorization

Classification algorithm (Random Forest / SVM)

Custom dataset of resumes labeled with personality types

The final model is saved as model.pkl, and the TF-IDF vectorizer as vectorizer.pkl.

📝 Future Enhancements

Web UI using Flask / Streamlit

Improved accuracy with transformer-based models (BERT)

Support for multiple personality frameworks (MBTI, Big Five)
