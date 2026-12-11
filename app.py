import math
import re

import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

model = joblib.load('spam_model.pkl')
tfidf = joblib.load('tfidf.pkl')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)


st.set_page_config(page_title="SMS Spam Detector", page_icon="🛡️")
st.title("🛡️ SMS Spam Detector")
st.write("Paste an English SMS or email text and click **Check**.")

text = st.text_area("Message:", height=150)

if st.button("Check"):
    if text.strip() == "":
        st.warning("Please type a message first.")
    else:
        vec = tfidf.transform([clean_text(text)])
        pred = model.predict(vec)[0]
        score = model.decision_function(vec)[0]
        spam_prob = 1 / (1 + math.exp(-score))
        confidence = spam_prob if pred == 1 else 1 - spam_prob

        if pred == 1:
            st.error(f"🚫 SPAM (confidence: {confidence * 100:.1f}%)")
        else:
            st.success(f"✅ NOT SPAM (confidence: {confidence * 100:.1f}%)")
