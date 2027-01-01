# Verified evaluation results | January 1, 2027

41,157 original tweets; 41,148 valid, unique records after normalization and de-duplication. Three labels (Negative, Neutral, Positive). Seed 42 stratified splits: 28,802 training; 6,173 validation; 6,173 held-out test. No exact text overlap. Both models used the full identical split. The LSTM tokenizer was fit on training only; DistilBERT used the pretrained subword tokenizer.

| Model | Train records | Epochs completed | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| lstm | 28,802 | 4 | 82.99% | 82.23% | 81.27% | 81.67% |
| distilbert | 28,802 | 3 | 72.51% | 70.93% | 69.65% | 70.19% |

BiLSTM completed four epochs (early stopping from a five-epoch budget, restoring best validation-loss weights). DistilBERT completed three epochs on CPU using the pretrained encoder with the first five transformer layers and embeddings frozen, final transformer layer and classification head trainable. Best validation accuracy 73.48%; checkpoint selected using minimum validation loss. The trainable parameter counts and optimization budgets differ, so this is a comparison of these implementations, not a claim that LSTM generally outperforms transformers. A full-encoder fine-tuning experiment on GPU is a possible future improvement. In this experiment BiLSTM performed better on both accuracy and macro F1; neutral tweets were especially difficult for DistilBERT. Model confidence is not calibrated.

## Evidence
- `eda.png`: class distribution and tweet lengths
- `lstm_confusion.png`, `distilbert_confusion.png`: held-out confusion matrices
- `lstm_history.png`, `distilbert_history.png`: learning histories
- `lstm.json`, `distilbert.json`: per-class precision/recall/F1, support, matrices and training metadata
- `comparison.csv`: raw comparison table
- `app_test.txt`: real saved models loaded in Streamlit; both prediction workflows and empty-input checks passed

## Reproduction
Install requirements; download original data via linked Kaggle dataset; run the documented commands, or extract the separately delivered trained model ZIP into the repository root. No raw dataset or model weights are committed to GitHub. Models are supplied separately. This is an educational experiment on historical English tweets, not a general-purpose classifier.

## Visual verification limitation
The Streamlit AppTest executed prediction in the actual app for both trained models. A live browser screenshot could not be captured in this CPU workspace because its Chromium executable was absent and the browser download returned HTTP 403. The app can be launched locally with the delivered models to capture a screenshot. No substitute or mock screenshot is presented as evidence.
