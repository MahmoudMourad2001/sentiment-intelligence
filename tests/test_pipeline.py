import numpy as np
import pandas as pd
import pytest
from src.data import load_csv, get_splits, LABELS
from src.preprocess import clean_text,transformer_text
from src.predict import format_prediction,available_models

def test_negation_and_hashtags():
    cleaned=clean_text("I don't like #delays! @user https://example.com 123")
    assert "not" in cleaned.split() and "delay" in cleaned.split()
    assert "123" not in cleaned and "http" not in cleaned and "user" not in cleaned

def test_transformer_preserves_context():
    assert transformer_text("I LOVE it! Not bad.") == "I LOVE it! Not bad."

def test_dedup_conflict(tmp_path):
    p=tmp_path/"data.csv"
    pd.DataFrame({"OriginalTweet":["wow","wow","ambiguous","ambiguous",None,"ok"],"Sentiment":["Positive","Extremely Positive","Negative","Neutral","Positive","Neutral"]}).to_csv(p,index=False,encoding="ISO-8859-1")
    _,d=load_csv(p)
    assert set(d.Text)=={"wow","ok"}
    assert set(d.target)=={1,2}

def test_probabilities():
    label,confidence,p=format_prediction([.1,.2,.7])
    assert label=="Positive" and confidence==.7 and list(p)==LABELS
    with pytest.raises(ValueError):format_prediction([.1,.2,.3])

def test_missing_checkpoints(tmp_path):
    assert available_models(tmp_path)==[]
