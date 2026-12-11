# SMS Spam Detection System

**Live demo:** https://sms-spam-detection-ewtnsgqsd9mwu8baeb7kx9.streamlit.app

Classifies an SMS as Spam or Not Spam using Machine Learning.

## Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 0.9729 | 0.9905 | 0.7939 | 0.8814 |
| Logistic Regression | 0.9555 | 1.0000 | 0.6489 | 0.7870 |
| SVM | 0.9778 | 0.9737 | 0.8473 | 0.9061 |
| Random Forest | 0.9768 | 0.9820 | 0.8321 | 0.9008 |

## Approach
- Dataset: SMS Spam Collection (5,572 messages, 5,169 after removing duplicates), from Kaggle/UCI
- Preprocessing: lowercase, remove symbols, stopwords, Porter stemming
- Features: TF-IDF (3000 features)
- Best model: SVM (97.78% accuracy, 0.906 F1)
- Confidence shown in the app is approximate (derived from the SVM decision score)

## Tech
Python, Pandas, NLTK, Scikit-learn, Streamlit, Google Colab

## Future work
Telugu support, LSTM/BERT

