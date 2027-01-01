from pathlib import Path
import json
import numpy as np
from .preprocess import clean_text, transformer_text
from .data import LABELS

class RecurrentPredictor:
    def __init__(self, path, model):
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import tokenizer_from_json
        path=Path(path)/model
        self.net=tf.keras.models.load_model(path/f"{model}_model.keras",compile=False)
        self.tokenizer=tokenizer_from_json((path/"keras_tokenizer.json").read_text())
        self.config=json.loads((path/"sequence_config.json").read_text())
        assert self.config["labels"]==LABELS
    def predict(self,text):
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        seq=self.tokenizer.texts_to_sequences([clean_text(text)])
        array=pad_sequences(seq,maxlen=self.config["max_len"],padding=self.config["padding"],truncating=self.config["truncating"])
        return np.asarray(self.net(array,training=False))[0]

class TransformerPredictor:
    def __init__(self,path):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        root=Path(path)/"distilbert"
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
        self.net=AutoModelForSequenceClassification.from_pretrained(root,local_files_only=True).to(self.device).eval()
        assert [self.net.config.id2label[i] for i in range(3)]==LABELS
    def predict(self,text):
        import torch
        inputs=self.tokenizer(transformer_text(text),return_tensors="pt",max_length=128,truncation=True)
        with torch.inference_mode():
            output=self.net(**{k:v.to(self.device) for k,v in inputs.items()}).logits
        return output.softmax(-1).cpu().numpy()[0]

def available_models(path):
    root=Path(path)
    models=[m for m in ("lstm","rnn") if all((root/m/f).is_file() for f in [f"{m}_model.keras","keras_tokenizer.json","sequence_config.json"])]
    bert=root/"distilbert"
    if (bert/"config.json").is_file() and ((bert/"model.safetensors").is_file() or (bert/"pytorch_model.bin").is_file()) and (bert/"tokenizer_config.json").is_file():
        models.append("distilbert")
    return models

def format_prediction(probabilities):
    p=np.asarray(probabilities,dtype=float)
    if p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-4):
        raise ValueError("Expected three valid class probabilities")
    return LABELS[p.argmax()], float(p.max()), dict(zip(LABELS,map(float,p)))
