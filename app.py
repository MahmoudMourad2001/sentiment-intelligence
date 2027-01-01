from pathlib import Path
import os, json
import pandas as pd
import streamlit as st
from src.predict import available_models, RecurrentPredictor, TransformerPredictor, format_prediction

ROOT=Path(__file__).resolve().parent
MODELS=Path(os.environ.get("SENTIMENT_MODELS",ROOT/"models"))
REPORTS=ROOT/"reports"
NAME={"lstm":"Bidirectional LSTM","rnn":"Simple RNN","distilbert":"DistilBERT"}
st.set_page_config(page_title="Sentiment Intelligence",page_icon="💬",layout="wide")
st.title("Sentiment Intelligence")
st.caption("LSTM & Transformers • Three-class text classification • COVID-19 tweets")
st.info("A research demonstration trained on pandemic-era English tweets. Confidence is a model score, not a guarantee.")
available=available_models(MODELS)
if not available:
    st.warning("No trained model found. Follow the README training instructions, then reopen this app.")
    st.stop()

@st.cache_resource
def get_predictor(model,path):
    return TransformerPredictor(path) if model=="distilbert" else RecurrentPredictor(path,model)

left,right=st.columns([3,2])
with left:
    model=st.selectbox("Choose a model",available,format_func=NAME.get)
    text=st.text_area("Enter an English tweet or text",height=160,placeholder="Example: I'm not happy about the delays, but the staff were helpful.")
    if st.button("Predict sentiment",type="primary",use_container_width=True):
        if not text.strip():
            st.warning("Enter text before predicting.")
        else:
            try:
                pred,confidence,probs=format_prediction(get_predictor(model,str(MODELS)).predict(text))
                st.metric("Predicted sentiment",pred)
                st.metric("Model confidence",f"{confidence:.1%}")
                st.bar_chart(pd.Series(probs,name="Probability"))
                st.dataframe(pd.DataFrame({"Sentiment":list(probs),"Probability":[f"{v:.2%}" for v in probs.values()]}),hide_index=True)
            except Exception as exc:
                st.error(f"Prediction unavailable: {type(exc).__name__}. Check model files and dependencies.")
with right:
    st.subheader("Held-out evaluation")
    rows=[]
    for m in available:
        p=REPORTS/f"{m}.json"
        if p.exists():
            result=json.loads(p.read_text())
            st.caption(f"{NAME[m]}: {result['train_n']:,} training examples • {result['test_n']:,} held-out test examples")
            rows.append({"Model":NAME[m],"Accuracy":result["accuracy"],"Macro F1":result["macro_f1"]})
    if rows:
        st.dataframe(pd.DataFrame(rows).style.format({"Accuracy":"{:.1%}","Macro F1":"{:.1%}"}),hide_index=True)
    else:
        st.caption("No verified evaluation report available.")
    st.caption("Model comparisons are only fair when the same test set is used and training budgets are disclosed.")
