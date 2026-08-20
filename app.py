import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt

# import feature extraction 
from feature_extraction import extract_features

# page configure using streamlit
st.set_page_config(
    page_title="XAI Phishing Detector",
    layout="wide"
)

st.title("Explainable AI (XAI) Phishing Detector")
st.write(
    "Paste an email body below. The system calculates phishing probability "
    "and breaks down **why** the decision was made using SHAP values."
)

#loading model and shap explainer
@st.cache_resource
def load_artifacts():
    with open('phishing_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('shap_explainer.pkl', 'rb') as f:
        explainer = pickle.load(f)
    return model, explainer

try:
    model, explainer = load_artifacts()
except FileNotFoundError as e:
    st.error(" Artifact files (`phishing_model.pkl` or `shap_explainer.pkl`) missing. Run `train.py` first!")
    st.stop()

#streamlit frontend interface
email_text = st.text_area(
    "Email Content:", 
    height=200, 
    placeholder="Paste suspicious or legitimate email text here..."
)

if st.button("Analyze Email", type="primary"):
    if not email_text.strip():
        st.warning("Please enter an email body to analyze.")
    else:
  
        input_df = pd.DataFrame([{'body': email_text}])
        features = extract_features(input_df)

    
        prob_phishing = float(model.predict_proba(features)[0][1])
        is_phishing = prob_phishing > 0.5

        st.markdown("---")
        col1, col2 = st.columns([1, 2])

     
        with col1:
            st.subheader("Verdict")
            if is_phishing:
                st.error(f" **PHISHING DETECTED**\n\nRisk Score: **{prob_phishing * 100:.1f}%**")
            else:
                st.success(f" **LEGITIMATE EMAIL**\n\nRisk Score: **{prob_phishing * 100:.1f}%**")

            st.write("**Extracted Features:**")
            st.json(features.iloc[0].to_dict())

        # xai explanation using shap
        with col2:
            st.subheader("XAI Explanation (SHAP Waterfall Plot)")
            st.caption(
                "Red bars push the prediction score **higher** (more suspicious/phishing). "
                "Blue bars push the score **lower** (more legitimate)."
            )

          
            shap_values = explainer(features)

          
            if len(shap_values.shape) == 3:
                single_explanation = shap_values[0, :, 1]
            elif len(shap_values.shape) == 2 and shap_values.shape[0] == 1:
                
                single_explanation = shap_values[0]
            else:
                single_explanation = shap_values

            # matplotlib waterfall plot
            fig, ax = plt.subplots(figsize=(8, 4))
            shap.plots.waterfall(single_explanation, show=False)
            plt.tight_layout()
            
            st.pyplot(fig)