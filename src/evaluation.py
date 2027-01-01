import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import LABELS

def evaluate(y, probabilities, name, directory, metadata):
    p = np.asarray(probabilities)
    if p.shape != (len(y), 3) or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-4):
        raise ValueError("Invalid prediction probabilities")
    pred = p.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y,pred,average="macro",zero_division=0)
    result = {"model":name,"accuracy":float(accuracy_score(y,pred)),"macro_precision":float(precision),
              "macro_recall":float(recall),"macro_f1":float(f1),"test_n":len(y),"classification_report":classification_report(y,pred,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0),
              "confusion_matrix":confusion_matrix(y,pred,labels=[0,1,2]).tolist(),**metadata}
    directory = Path(directory); directory.mkdir(parents=True,exist_ok=True)
    (directory/f"{name}.json").write_text(json.dumps(result,indent=2))
    fig,ax=plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(np.array(result["confusion_matrix"]),display_labels=LABELS).plot(ax=ax,cmap="Blues",colorbar=False)
    ax.set_title(f"{name}: held-out test set");fig.tight_layout();fig.savefig(directory/f"{name}_confusion.png",dpi=150);plt.close(fig)
    return result
