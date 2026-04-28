# ========================
# IMPORTS
# ========================
import streamlit as st
import pandas as pd
import numpy as np
import re
from string import punctuation
import io

import nltk
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords
from nltk.stem.wordnet import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ========================
# PAGE CONFIG
# ========================
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="💬",
    layout="wide"
)

# ========================
# SIDEBAR NAVIGATION
# ========================
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "📊 Batch Analysis", "📈 Model Performance", "ℹ️ About"]
)

# ========================
# CLEANING FUNCTION
# ========================
stop_words = set(stopwords.words('english'))
punct = set(punctuation)
stuff_to_be_removed = stop_words | punct

def clean_text(text):
    text = str(text)
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = re.sub(r'(\d|\W)+', ' ', text)
    text = text.split()
    lem = WordNetLemmatizer()
    text = [lem.lemmatize(word) for word in text if word not in stuff_to_be_removed]
    return " ".join(text)

# ========================
# LOAD & TRAIN MODEL (Cached)
# ========================
@st.cache_resource(show_spinner="⏳ Training model, please wait...")
def load_model():
    df = pd.read_csv("Train_Data.csv", encoding='latin-1')
    df['text'] = df['text'].fillna("").astype(str)
    df['selected_text'] = df['selected_text'].fillna("").astype(str)

    # Combine text + selected_text for richer signal
    df['combined'] = df['text'] + " " + df['selected_text']

    cleaned = df['combined'].apply(clean_text)

    tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 3),
        sublinear_tf=True
    )

    X = tfidf.fit_transform(cleaned)
    y = df['sentiment']

    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        C=5
    )
    model.fit(X, y)

    # Validation split for performance page
    X_train, X_val, y_train, y_val = train_test_split(
        cleaned, y, test_size=0.2, random_state=42, stratify=y
    )
    X_tr = tfidf.transform(X_train)
    X_v  = tfidf.transform(X_val)
    model_eval = LogisticRegression(
        max_iter=1000, class_weight='balanced', C=5
    )
    model_eval.fit(X_tr, y_train)
    val_preds = model_eval.predict(X_v)

    metrics = {
        'accuracy': accuracy_score(y_val, val_preds),
        'report': classification_report(y_val, val_preds, output_dict=True),
        'y_val': y_val.tolist(),
        'val_preds': val_preds.tolist(),
        'classes': model.classes_.tolist()
    }

    return model, tfidf, metrics

model, tfidf, metrics = load_model()

# ========================
# HELPER: Predict single text
# ========================
EMOJI = {'positive': '😊', 'negative': '😡', 'neutral': '😐'}
COLOR = {'positive': 'green', 'negative': 'red', 'neutral': 'gray'}

def predict(text):
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    proba_dict = dict(zip(model.classes_, proba))
    return pred, proba_dict, cleaned

# ========================
# PAGE 1 — HOME
# ========================
if page == "🏠 Home":
    st.title("💬 Sentiment Analysis App")
    st.write("Enter a sentence and the model will predict if it's **Positive**, **Negative**, or **Neutral**.")

    user_input = st.text_area("✍️ Enter your text here:", height=120)

    if st.button("🔍 Predict", use_container_width=True):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some text first.")
        else:
            pred, proba_dict, cleaned = predict(user_input)

            st.divider()

            # Result badge
            col1, col2 = st.columns([1, 2])
            with col1:
                if pred == 'positive':
                    st.success(f"{EMOJI[pred]}  **Positive Sentiment**")
                elif pred == 'negative':
                    st.error(f"{EMOJI[pred]}  **Negative Sentiment**")
                else:
                    st.info(f"{EMOJI[pred]}  **Neutral Sentiment**")

            with col2:
                st.caption("🧹 Cleaned Text:")
                st.code(cleaned if cleaned else "(empty after cleaning)")

            st.divider()

            # Confidence bars
            st.subheader("📊 Confidence Scores")
            bar_colors = {'positive': '🔵', 'negative': '🔴', 'neutral': '⚪'}

            for sentiment in ['positive', 'negative', 'neutral']:
                prob = proba_dict.get(sentiment, 0) * 100
                st.write(f"{bar_colors[sentiment]} **{sentiment.capitalize()}**")
                st.progress(prob / 100)
                st.caption(f"{prob:.2f}%")

# ========================
# PAGE 2 — BATCH ANALYSIS
# ========================
elif page == "📊 Batch Analysis":
    st.title("📊 Batch Sentiment Analysis")
    st.write("Upload a CSV file with a **`text`** column and get predictions for all rows.")

    uploaded = st.file_uploader("📁 Upload your CSV", type=["csv"])

    if uploaded:
        try:
            df_upload = pd.read_csv(uploaded, encoding='latin-1')

            if 'text' not in df_upload.columns:
                st.error("❌ Your CSV must have a column named **`text`**.")
            else:
                st.success(f"✅ Loaded {len(df_upload)} rows.")
                st.dataframe(df_upload.head(), use_container_width=True)

                if st.button("🚀 Run Batch Prediction", use_container_width=True):
                    with st.spinner("Analyzing..."):
                        df_upload['text'] = df_upload['text'].fillna("").astype(str)
                        preds, probas = [], []

                        for txt in df_upload['text']:
                            p, prob_dict, _ = predict(txt)
                            preds.append(p)
                            probas.append(max(prob_dict.values()) * 100)

                        df_upload['predicted_sentiment'] = preds
                        df_upload['confidence_%'] = [f"{p:.1f}" for p in probas]

                    st.success("✅ Done!")
                    st.dataframe(df_upload[['text', 'predicted_sentiment', 'confidence_%']], use_container_width=True)

                    # Summary chart
                    st.subheader("📊 Sentiment Distribution")
                    counts = df_upload['predicted_sentiment'].value_counts()
                    fig, ax = plt.subplots(figsize=(5, 3))
                    bars = ax.bar(counts.index, counts.values,
                                  color=['#2ecc71' if x == 'positive' else '#e74c3c' if x == 'negative' else '#95a5a6'
                                         for x in counts.index])
                    ax.bar_label(bars, padding=3)
                    ax.set_ylabel("Count")
                    ax.set_title("Predicted Sentiment Distribution")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                    # Download results
                    csv_out = df_upload.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="⬇️ Download Results as CSV",
                        data=csv_out,
                        file_name="sentiment_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as e:
            st.error(f"❌ Error reading file: {e}")

# ========================
# PAGE 3 — MODEL PERFORMANCE
# ========================
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
    st.write("Evaluation results on a held-out **20% validation set** from the training data.")

    # Accuracy
    acc = metrics['accuracy']
    st.metric(label="✅ Overall Accuracy", value=f"{acc*100:.2f}%")

    st.divider()

    # Classification Report Table
    st.subheader("📋 Classification Report")
    report_df = pd.DataFrame(metrics['report']).transpose().round(3)
    report_df = report_df.drop(index=['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    st.dataframe(report_df[['precision', 'recall', 'f1-score', 'support']], use_container_width=True)

    st.divider()

    # Confusion Matrix
    st.subheader("🔲 Confusion Matrix")
    classes = metrics['classes']
    cm = confusion_matrix(metrics['y_val'], metrics['val_preds'], labels=classes)

    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title("Confusion Matrix (Validation Set)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.divider()

    # Per-class F1 bar chart
    st.subheader("📊 F1-Score per Class")
    f1_scores = {k: v['f1-score'] for k, v in metrics['report'].items()
                 if k in classes}
    fig2, ax2 = plt.subplots(figsize=(5, 3))
    bar_colors = ['#2ecc71' if k == 'positive' else '#e74c3c' if k == 'negative' else '#95a5a6'
                  for k in f1_scores.keys()]
    bars2 = ax2.bar(f1_scores.keys(), f1_scores.values(), color=bar_colors)
    ax2.bar_label(bars2, fmt='%.2f', padding=3)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel("F1-Score")
    ax2.set_title("F1-Score by Sentiment Class")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# ========================
# PAGE 4 — ABOUT
# ========================
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")

    st.markdown("""
    ## 💬 Sentiment Analysis App
    This application was built as a **graduation project** to analyze the sentiment of English text
    and classify it as **Positive**, **Negative**, or **Neutral**.

    ---

    ### 🛠️ Technologies Used
    | Component | Technology |
    |---|---|
    | Language | Python 3 |
    | Web Framework | Streamlit |
    | ML Model | Logistic Regression |
    | Text Features | TF-IDF (trigrams) |
    | NLP | NLTK (Lemmatization, Stopwords) |

    ---

    ### 🧠 How It Works
    1. User inputs a sentence (or uploads a CSV).
    2. Text is **cleaned**: punctuation removed, lowercased, lemmatized.
    3. Text is converted to **TF-IDF vectors** (up to 3-word combinations).
    4. A **Logistic Regression** model predicts the sentiment.
    5. Confidence scores are shown for all 3 classes.

    ---

    ### 📁 Dataset
    - **Training set**: ~27,000 tweets with sentiment labels (positive / negative / neutral).
    - **Source**: Twitter Sentiment Dataset.

    ---

    ### 📬 Contact
    Feel free to reach out for questions or collaboration!
    """)
