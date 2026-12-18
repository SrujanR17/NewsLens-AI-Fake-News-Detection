
import streamlit as st
import joblib
import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="NewsLens AI",
    page_icon="📰",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "fake_news_model.pkl"
    )

model = load_model()

results = pd.read_csv(
    BASE_DIR / "model_results.csv"
)

cv_results = pd.read_csv(
    BASE_DIR / "cross_validation_results.csv"
)

best_model = cv_results.loc[
    cv_results["Cross Validation F1"].idxmax(),
    "Model"
]

best_result = results.loc[
    results["Model"] == best_model
].iloc[0]

st.markdown("""
<style>
.stButton > button {
    background-color: #2A9D8F;
    color: white;
    width: 100%;
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"\(reuters\)", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


st.title("📰 NewsLens AI")

st.subheader("Intelligent News Classification System")

st.write(
    "Analyse news articles using Machine "
    "Learning and Natural Language Processing."
)

col1, col2 = st.columns(2)

col1.metric(
    "Test Accuracy",
    f"{best_result['Accuracy'] * 100:.2f}%"
)

col2.metric(
    "Macro F1-Score",
    f"{best_result['F1 Score'] * 100:.2f}%"
)

st.sidebar.header("Project Information")
st.sidebar.write("M516 - Business Project in Big Data & AI")
st.sidebar.write("Developed by Sparsh Srujan Reddy Sama")
st.sidebar.write(f"Selected Model: {best_model}")
st.sidebar.write("Feature Extraction: TF-IDF")
st.sidebar.write("Dataset: ISOT Fake News Dataset")

st.divider()

news = st.text_area(
    "Enter the complete news article:",
    height=250
)

if st.button("Analyse Article"):

    cleaned_news = clean_text(news)

    if not cleaned_news:

        st.warning("Please enter valid news text.")

    else:

        prediction = model.predict(
            [cleaned_news]
        )[0]

        if prediction == 0:
            st.error("Potentially Fake News")
        else:
            st.success("Potentially Real News")

        st.info(
            "This prediction is based on learned "
            "textual patterns and does not "
            "independently verify factual accuracy."
        )

st.divider()

st.caption(
    "NewsLens AI | Academic Project | M516"
)
