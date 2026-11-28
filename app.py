
import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("models/spam_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered"
)

# Application title
st.title("📧 Spam Email Detection")
st.write("Enter an email subject and message to check whether it is spam.")

# User inputs
subject = st.text_input("Email Subject")

message = st.text_area("Email Message", height=200)

# Prediction button
if st.button("Check Email"):

    if not subject.strip() and not message.strip():
        st.warning("Please enter an email subject or message.")

    else:
        # Combine subject and message
        email_text = subject + " " + message

        # Convert text into TF-IDF features
        email_tfidf = tfidf.transform([email_text])

        # Predict
        prediction = model.predict(email_tfidf)[0]

        # Prediction probability
        probabilities = model.predict_proba(email_tfidf)[0]
        confidence = max(probabilities) * 100

        # Display result
        if prediction == "spam":
            st.error("⚠️ This email is SPAM!")
        else:
            st.success("✅ This email is NOT SPAM.")

        st.write(f"Prediction confidence: {confidence:.2f}%")
