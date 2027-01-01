import re
import html
from functools import lru_cache
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

@lru_cache(maxsize=1)
def resources():
    return set(stopwords.words("english")) - {"not", "no", "nor", "never"}, WordNetLemmatizer()

def clean_text(value):
    text = html.unescape(str(value)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>|@\w+", " ", text)
    text = emoji.replace_emoji(text, replace=" ")
    text = contractions.fix(text)
    text = text.replace("#", "")
    tokens = re.findall(r"[a-z]+", text)
    stops, lemma = resources()
    return " ".join(lemma.lemmatize(token) for token in tokens if token not in stops)

def transformer_text(value):
    # Keep context, punctuation, negation and word order for pretrained tokenizer.
    return str(value).strip()
