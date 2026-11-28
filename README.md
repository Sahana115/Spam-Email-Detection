# Spam Email Detection Using Machine Learning

## Project Overview
This project detects whether an email is Spam or Not Spam (Ham) using Natural Language Processing (NLP) and Machine Learning.

The model analyzes email subject and message content and predicts the email category.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
- Joblib

## Dataset
- Enron Email Dataset
- 33,716 original email records
- Email subjects, message content, and spam/ham labels

## Project Workflow
1. Data loading and exploration
2. Data cleaning and preprocessing
3. Text feature extraction using TF-IDF
4. Training using Multinomial Naive Bayes
5. Model evaluation
6. Building a web application using Streamlit

## Model Performance
- Algorithm: Multinomial Naive Bayes
- Accuracy: 98.29%
- Evaluation: Precision, Recall, F1-score and Confusion Matrix

## How to Run the Project

1. Clone this repository:
   `git clone https://github.com/Sahana115/Spam-Email-Detection.git`

2. Install dependencies:
   `pip install -r requirements.txt`

3. Run the Streamlit application:
   `streamlit run app.py`

## Project Structure
- `app.py` – Streamlit web application
- `train_model.py` – Model training script
- `models/` – Saved trained model and TF-IDF vectorizer
- `data/` – Dataset (not included in this repository)
- `requirements.txt` – Project dependencies

## Author
Sahana Priya I P
