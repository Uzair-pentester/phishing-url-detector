"""
app.py
------
The web app (Streamlit). It loads model.pkl, asks the user for a URL,
and shows: result (LEGIT / PHISHING), confidence %, and the reasons.

Run:  streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

from features import extract_features, explain_url, FEATURE_NAMES

# ------------------------------------------------------------------
# Page setup + dark, modern look (a little CSS)
# ------------------------------------------------------------------
st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #e6e6e6; }
    .result-box { padding: 28px; border-radius: 16px; text-align: center; margin: 20px 0; }
    .legit   { background: #0e2a1b; border: 2px solid #22c55e; }
    .phish   { background: #2e1215; border: 2px solid #ef4444; }
    .big     { font-size: 2.6rem; font-weight: 800; margin: 0; }
    .conf    { font-size: 1.2rem; color: #cbd5e1; margin-top: 6px; }
    .reason  { background: #1a1d27; border-left: 4px solid #6366f1; padding: 10px 14px;
               border-radius: 8px; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Load the trained model (cached so it loads only once)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


try:
    model = load_model()
except FileNotFoundError:
    st.error("model.pkl not found. Please run  `python train.py`  first.")
    st.stop()


def predict(url):
    """Return (is_phishing, confidence_percent) for a URL."""
    # Turn the URL into a 1-row table with the 10 features
    row = pd.DataFrame([extract_features(url)])[FEATURE_NAMES]
    # predict_proba gives [probability of Legit, probability of Phishing]
    prob_legit, prob_phish = model.predict_proba(row)[0]
    if prob_phish >= 0.5:
        return True, prob_phish * 100
    return False, prob_legit * 100


# ------------------------------------------------------------------
# Example buttons: clicking one fills the text box
# ------------------------------------------------------------------
EXAMPLES = {
    "✅ Legit example": "https://www.google.com",
    "🚨 Phishing example 1": "http://192.168.1.1/verify/account@paypal-login.com",
    "🚨 Phishing example 2": "http://secure.paypal.com.verify-account.xyz/signin/update/index.php",
}


def set_example(url):
    st.session_state["url_input"] = url


# ------------------------------------------------------------------
# Page content
# ------------------------------------------------------------------
st.title("🛡️ Phishing URL Detector")
st.caption("Paste a link and the AI will tell you if it looks safe, and why.")

url = st.text_input("Paste URL here", key="url_input", placeholder="https://example.com/login")

st.write("Try an example:")
cols = st.columns(3)
for col, (label, example_url) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(example_url,), use_container_width=True)

if st.button("Check URL", type="primary", use_container_width=True):
    if not url.strip():
        st.warning("Please paste a URL first.")
    else:
        is_phishing, confidence = predict(url)
        reasons = explain_url(url)

        # Big result box
        if is_phishing:
            st.markdown(
                '<div class="result-box phish"><p class="big">🚨 PHISHING</p>'
                '<p class="conf">Confidence: {:.0f}%</p></div>'.format(confidence),
                unsafe_allow_html=True)
            st.subheader("Reasons")
        else:
            st.markdown(
                '<div class="result-box legit"><p class="big">✅ LEGIT</p>'
                '<p class="conf">Confidence: {:.0f}%</p></div>'.format(confidence),
                unsafe_allow_html=True)
            st.subheader("Notes")

        # Reasons list
        for reason in reasons:
            st.markdown('<div class="reason">• ' + reason + '</div>', unsafe_allow_html=True)

        st.caption("BUILT BY UZAIR KHAN | AI PROJECT | PHISHING URL DETECTOR.")
