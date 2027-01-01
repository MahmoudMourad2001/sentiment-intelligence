from pathlib import Path
import hashlib
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

SEED = 42
LABELS = ["Negative", "Neutral", "Positive"]
MAP = {"Extremely Negative": "Negative", "Negative": "Negative", "Neutral": "Neutral",
       "Positive": "Positive", "Extremely Positive": "Positive"}

def load_csv(path):
    raw = pd.read_csv(path, encoding="ISO-8859-1")
    data = raw.rename(columns={"OriginalTweet": "Text", "Sentiment": "Label"})[["Text", "Label"]].dropna().copy()
    data["Text"] = data.Text.str.strip()
    data = data[(data.Text != "") & (data.Label != "Irrelevant")]
    unknown = set(data.Label) - set(MAP)
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")
    data["Label"] = data.Label.map(MAP)
    data = data.drop_duplicates()
    # Identical text with contradictory labels is ambiguous, not training evidence.
    conflict = data.groupby("Text").Label.transform("nunique") > 1
    data = data[~conflict].drop_duplicates("Text").reset_index(drop=True)
    encoder = LabelEncoder().fit(LABELS)
    data["target"] = encoder.transform(data.Label)
    return raw, data

def get_splits(path):
    raw, data = load_csv(path)
    train_val, test = train_test_split(data, test_size=.15, stratify=data.target, random_state=SEED)
    train, val = train_test_split(train_val, test_size=.15 / .85, stratify=train_val.target, random_state=SEED)
    train, val, test = (d.reset_index(drop=True) for d in [train, val, test])
    assert not (set(train.Text) & set(val.Text) or set(train.Text) & set(test.Text) or set(val.Text) & set(test.Text))
    return raw, data, train, val, test

def dataset_report(path, report_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    raw, data, train, val, test = get_splits(path)
    report_dir = Path(report_dir); report_dir.mkdir(exist_ok=True, parents=True)
    counts = {str(k): int(v) for k,v in data.Label.value_counts().items()}
    report = {"source": "https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification",
              "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "raw_shape": list(raw.shape),
              "clean_rows":len(data), "counts":counts, "label_mapping":dict(enumerate(LABELS)),
              "seed":SEED, "splits":{name:{"n":len(df),"class_counts":{str(k):int(v) for k,v in df.Label.value_counts().items()}} for name,df in [("train",train),("validation",val),("test",test)]},
              "duplicates_or_invalid_removed":len(raw)-len(data)}
    (report_dir/"data_profile.json").write_text(json.dumps(report, indent=2))
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    data.Label.value_counts().reindex(LABELS).plot.bar(ax=axes[0], color=["#d65c5c","#819ca9","#3ca58b"], rot=0)
    axes[0].set_title("Three-class sentiment distribution"); axes[0].set_ylabel("Tweets")
    data.Text.str.split().str.len().plot.hist(bins=35,ax=axes[1],color="#405c8a")
    axes[1].set_title("Tweet word-count distribution"); axes[1].set_xlabel("Words")
    fig.tight_layout();fig.savefig(report_dir/"eda.png",dpi=150);plt.close(fig)
    return report

def subset(df, limit):
    if limit is None or limit >= len(df):
        return df
    selected,_ = train_test_split(df, train_size=limit,stratify=df.target,random_state=SEED)
    return selected.reset_index(drop=True)
