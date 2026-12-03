import streamlit as st
from transformers import pipeline

st.title("twitter_cleaned_data", anchor=None, help=None, icon=None, width="stretch", text_alignment="left", wrap=True)


review = st.text_area("Enter your review", value="", height=None, max_chars=None, key=None, help=None, on_change="rerun", 
             args=None, kwargs=None, placeholder=None, disabled=False, 
             required=False, label_visibility="visible", width="stretch", bind=None, persist_state=None)




classifier = pipeline(
    "sentiment-analysis",
    model = r"./bert_sentiment_model",
    tokenizer = r"./bert_sentiment_model"
)


button = st.button("Predict Sentiment", key=None, help=None, on_click=None, args=None, kwargs=None, 
                   type="secondary", icon=None, icon_position="left", disabled=False,
                     use_container_width=None, width="content", shortcut=None, wrap=None)

if button:
    prediction = classifier(review)

    st.markdown(f"Review: {review}")

    st.markdown(f"Sentiment: {prediction[0]['label']}")

    st.markdown(f"Confidence: {prediction[0]["score"]}")
