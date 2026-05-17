import streamlit as st
import pickle
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import sys

# Add src to path to import preprocess
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocess import preprocess_text

# Set Streamlit page config
st.set_page_config(page_title="AI Spam Detector", page_icon="🛡️", layout="wide")

# Custom CSS for Dark Futuristic AI Theme
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    h1, h2, h3 {
        color: #00ffcc !important;
        font-family: 'Courier New', Courier, monospace;
    }
    .stButton>button {
        background-color: #00ffcc;
        color: #000000;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #00ccaa;
        transform: scale(1.05);
    }
    .stTextInput>div>div>input, .stTextArea>div>textarea {
        background-color: #1e2530;
        color: #00ffcc;
        border: 1px solid #00ffcc;
        border-radius: 8px;
    }
    .stMarkdown {
        font-size: 16px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        animation: fadeIn 1s ease-in-out;
    }
    .spam {
        background-color: rgba(255, 0, 0, 0.2);
        border: 1px solid red;
        color: #ff4d4d;
    }
    .ham {
        background-color: rgba(0, 255, 0, 0.2);
        border: 1px solid #00ffcc;
        color: #00ffcc;
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    </style>
""", unsafe_allow_html=True)

# Load Models
@st.cache_resource
def load_models():
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    try:
        with open(os.path.join(models_dir, 'vectorizer.pkl'), 'rb') as f:
            vectorizer = pickle.load(f)
        with open(os.path.join(models_dir, 'naive_bayes_model.pkl'), 'rb') as f:
            nb_model = pickle.load(f)
        with open(os.path.join(models_dir, 'logistic_regression_model.pkl'), 'rb') as f:
            lr_model = pickle.load(f)
        return vectorizer, nb_model, lr_model
    except Exception as e:
        st.error(f"Error loading models: {e}. Please run `python src/train.py` first.")
        return None, None, None

vectorizer, nb_model, lr_model = load_models()

# Load Dataset for Visualizations
@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), 'dataset/sample_spam_data.csv')
    try:
        df = pd.read_csv(data_path)
        return df
    except:
        return None

df = load_data()

st.title("🛡️ AI Email Spam Detection System")
st.markdown("*A beginner-friendly Machine Learning project showcasing NLP techniques.*")

# Tabs
tab1, tab2, tab3 = st.tabs(["🚀 Live Prediction", "📊 Analytics & Visualizations", "📚 Mentor Guide (How it Works)"])

# TAB 1: Live Prediction
with tab1:
    st.header("Analyze an Email or Message")
    st.write("Type or paste an email below to see if it's Spam or Ham.")
    
    user_input = st.text_area("Enter message here:", height=150, placeholder="Congratulations! You've won a $1,000 gift card. Click here to claim.")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        model_choice = st.selectbox("Select Model:", ["Naive Bayes", "Logistic Regression"])
    
    if st.button("Predict"):
        if not user_input.strip():
            st.warning("Please enter some text to classify.")
        elif vectorizer is None:
            st.error("Models not found.")
        else:
            with st.spinner("Analyzing text using NLP..."):
                # Preprocess
                clean_text = preprocess_text(user_input)
                
                # Vectorize
                vec_text = vectorizer.transform([clean_text])
                
                # Predict
                if model_choice == "Naive Bayes":
                    prediction = nb_model.predict(vec_text)[0]
                    proba = nb_model.predict_proba(vec_text)[0]
                else:
                    prediction = lr_model.predict(vec_text)[0]
                    proba = lr_model.predict_proba(vec_text)[0]
                
                # Display Results
                st.subheader("Prediction Results")
                
                result_class = "spam" if prediction == 1 else "ham"
                result_text = "🚨 SPAM DETECTED" if prediction == 1 else "✅ SAFE (HAM)"
                confidence = proba[prediction] * 100
                
                st.markdown(f'<div class="prediction-box {result_class}">{result_text} (Confidence: {confidence:.2f}%)</div>', unsafe_allow_html=True)
                
                with st.expander("Show Preprocessing Pipeline"):
                    st.write("**1. Original Text:**", user_input)
                    st.write("**2. Cleaned & Stemmed Text:**", clean_text)
                    st.write("**3. TF-IDF Vector Shape:**", vec_text.shape)

# TAB 2: Analytics
with tab2:
    st.header("Data Insights")
    if df is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Spam vs Ham Distribution")
            fig, ax = plt.subplots()
            sns.countplot(data=df, x='label', palette=['#00ffcc', '#ff4d4d'], ax=ax)
            ax.set_facecolor('#0e1117')
            fig.patch.set_facecolor('#0e1117')
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            st.pyplot(fig)
            
        with col2:
            st.subheader("Word Cloud - Spam Messages")
            spam_words = " ".join(df[df['label'] == 'spam']['text'])
            wordcloud = WordCloud(width=800, height=400, background_color='#0e1117', colormap='Reds').generate(spam_words)
            fig, ax = plt.subplots()
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis("off")
            fig.patch.set_facecolor('#0e1117')
            st.pyplot(fig)
            
        st.subheader("Model Performance")
        st.markdown("""
        * **Naive Bayes Accuracy:** ~95%+ (Excellent baseline for text classification)
        * **Logistic Regression Accuracy:** ~95%+ (Strong linear classifier for TF-IDF features)
        
        *Note: In our synthetic dataset, both models perform exceptionally well due to the structured nature of the generated text. In real-world datasets like the SMS Spam Collection, Logistic Regression often has a slight edge on complex patterns.*
        """)
    else:
        st.warning("Dataset not found. Please run `generate_data.py` first.")

# TAB 3: Mentor Guide
with tab3:
    st.header("Mentor Guide: How does this work?")
    
    st.markdown("""
    ### 🧠 Step-by-Step AI Pipeline
    
    Building an AI isn't magic; it's a structured pipeline. Here is how our app works under the hood:
    
    #### 1. Data Collection
    We start with a dataset containing messages labeled as either **'spam'** or **'ham'** (not spam).
    
    #### 2. Data Preprocessing (NLP)
    Computers don't understand English; they understand numbers. Before feeding text to our model, we must clean it:
    * **Lowercasing**: `HELLO` and `hello` become the same word.
    * **Punctuation Removal**: Removes `!`, `?`, `,`, etc.
    * **Tokenization**: Splits a sentence into a list of words (`["You", "won", "a", "prize"]`).
    * **Stopword Removal**: Removes common, unhelpful words like `the`, `is`, `in`.
    * **Stemming**: Reduces words to their root form (e.g., `running` -> `run`).
    
    #### 3. Feature Extraction (TF-IDF)
    We convert the cleaned text into numbers using **TF-IDF (Term Frequency-Inverse Document Frequency)**:
    * **TF**: How often does a word appear in a message?
    * **IDF**: How rare is the word across *all* messages? (Rare words like "winner" or "urgent" get higher weights).
    
    #### 4. Model Training
    We trained two models:
    * **Naive Bayes**: Uses probability. "If the word 'prize' appears, there is a 90% chance it's spam."
    * **Logistic Regression**: Draws a mathematical line between spam features and ham features.
    
    #### 5. Prediction
    When you type a message in Tab 1, it goes through Steps 2 and 3, and then our trained model from Step 4 gives a prediction with a confidence score!
    """)
