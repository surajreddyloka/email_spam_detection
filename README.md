# 🛡️ AI Email Spam Detection System

Welcome to the **Email Spam Detection System**, a complete, beginner-friendly Machine Learning project designed to classify messages as *Spam* or *Not Spam (Ham)*. 

This project demonstrates a full Natural Language Processing (NLP) pipeline, model training, and a beautiful futuristic web interface built with Streamlit. It's perfect for college submissions, resume portfolios, and learning the fundamentals of AI.

---

## 🎯 Problem Statement
In the digital age, email and SMS spam is a significant problem, leading to phishing attacks, scams, and cluttered inboxes. The goal of this project is to build an intelligent system that can automatically read a text message, analyze its linguistic features using Machine Learning, and accurately classify it as "Spam" or "Ham".

## ✨ Features
- **Live Prediction**: Type or paste any message and get an instant Spam/Ham prediction.
- **NLP Preprocessing Pipeline**: View exactly how text is cleaned (lowercasing, punctuation removal, stopword removal, stemming, and TF-IDF vectorization).
- **Dual Model Comparison**: Compare predictions and confidence scores between **Naive Bayes** and **Logistic Regression**.
- **Data Visualizations**: Explore data distributions and Word Clouds for spam keywords.
- **Mentor Guide**: A built-in educational tab explaining the math and logic behind the AI simply.

---

## 📂 Folder Structure

```
email_spam_detection/
│
├── dataset/
│   └── sample_spam_data.csv       # Synthetic dataset generated for immediate use
│
├── models/                        # Saved models using Pickle
│   ├── vectorizer.pkl
│   ├── naive_bayes_model.pkl
│   └── logistic_regression_model.pkl
│
├── src/
│   ├── preprocess.py              # NLP preprocessing logic
│   └── train.py                   # Script to train and save ML models
│
├── app.py                         # Streamlit Frontend (UI & Visualizations)
├── generate_data.py               # Script to generate the synthetic dataset
├── requirements.txt               # Project dependencies
└── README.md                      # This documentation
```

---

## 🛠️ Installation & Setup

Follow these steps to run the project on your local machine.

### 1. Clone or Download the Project
Navigate to the project folder in your terminal.

### 2. Create a Virtual Environment (Optional but recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate Data and Train Models
If the `models/` directory is empty, run the following scripts to generate data and train the AI models:
```bash
python generate_data.py
python src/train.py
```

### 5. Run the Streamlit App
```bash
streamlit run app.py
```
*The app will automatically open in your default web browser.*

---

## 🚀 Deployment Guide (Streamlit Cloud)

Want to show this off on your resume? Deploy it for free on Streamlit Cloud!

1. Upload this entire project folder to a public **GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **"New app"**.
4. Select your repository, branch (`main`), and main file path (`app.py`).
5. Click **"Deploy"**.
6. *Optional*: If your app runs out of memory, reduce the `max_features` parameter in `src/train.py` from 3000 to 1000 and retrain before deploying.

---

## 🧠 Educational Breakdown (How it works)

If you are presenting this project in a viva or interview, here are the key concepts:

1. **Preprocessing (NLTK)**: Text is converted to lowercase. Punctuation and "stopwords" (common words like *the, is, in*) are removed because they don't help detect spam. "Stemming" converts words to their root form (e.g., *winning* -> *win*).
2. **Vectorization (TF-IDF)**: Text is converted to numerical matrices. Term Frequency-Inverse Document Frequency gives higher weight to words that are frequent in a specific message but rare overall (like *urgent*, *prize*).
3. **Naive Bayes**: A probabilistic classifier based on Bayes' Theorem. It assumes features (words) are independent. It is extremely fast and the industry standard baseline for text classification.
4. **Logistic Regression**: A linear model that estimates the probability of a binary outcome (Spam vs. Ham).

---

## 📝 License
This project is open-source and free to use for educational purposes. Happy Coding! 🚀
