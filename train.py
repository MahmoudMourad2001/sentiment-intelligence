"""Train and evaluate models against one deterministic, disjoint holdout split."""
import argparse, json, os, hashlib
from pathlib import Path
import numpy as np
from src.data import get_splits, dataset_report, subset, SEED, LABELS
from src.evaluation import evaluate
from src.preprocess import clean_text, transformer_text

def train_recurrent(train, val, test, args):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    import matplotlib.pyplot as plt
    tf.keras.utils.set_random_seed(SEED)
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tokenizer = Tokenizer(num_words=15000, oov_token="<OOV>")
    cleaned = train.Text.map(clean_text).tolist()
    tokenizer.fit_on_texts(cleaned)
    max_len = 48
    seq = lambda words: pad_sequences(tokenizer.texts_to_sequences(words), maxlen=max_len, padding="post", truncating="post")
    xtr,xv,xt=seq(cleaned),seq(val.Text.map(clean_text)),seq(test.Text.map(clean_text))
    name=args.model
    director=Path(args.model_dir)/name; director.mkdir(exist_ok=True,parents=True)
    layer=tf.keras.layers.SimpleRNN(32) if name=="rnn" else tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))
    model=tf.keras.Sequential([tf.keras.layers.Input((max_len,),dtype="int32"),
         tf.keras.layers.Embedding(min(15000,len(tokenizer.word_index)+1),48,mask_zero=True),layer,
         tf.keras.layers.Dropout(.3),tf.keras.layers.Dense(32,activation="relu"),tf.keras.layers.Dropout(.2),
         tf.keras.layers.Dense(3,activation="softmax")])
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    history=model.fit(xtr,train.target.to_numpy(),validation_data=(xv,val.target.to_numpy()),epochs=args.epochs or 5,batch_size=args.batch_size or 64,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True)],verbose=2)
    model.save(director/f"{name}_model.keras")
    # JSON instead of pickle for safe tokenizer restoration. LabelEncoder is represented in JSON.
    (director/"keras_tokenizer.json").write_text(tokenizer.to_json())
    (director/"sequence_config.json").write_text(json.dumps({"max_len":max_len,"padding":"post","truncating":"post","labels":LABELS},indent=2))
    p=np.asarray(model.predict(xt,batch_size=128,verbose=0))
    result=evaluate(test.target,p,name,args.report_dir,{"train_n":len(train),"val_n":len(val),"epochs":len(history.history["loss"]),"seed":SEED,"mode": "full" if args.limit_train is None else "subset"})
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,["loss","accuracy"]):
        ax.plot(history.history[metric],label="training");ax.plot(history.history["val_"+metric],label="validation");ax.set_title(metric);ax.set_xlabel("Epoch");ax.legend()
    fig.tight_layout();fig.savefig(Path(args.report_dir)/f"{name}_history.png",dpi=150);plt.close(fig)
    return result

def train_transformer(train,val,test,args):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup, DataCollatorWithPadding
    torch.manual_seed(SEED); torch.set_num_threads(args.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name="distilbert-base-uncased"
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    model=AutoModelForSequenceClassification.from_pretrained(model_name,num_labels=3,
        id2label=dict(enumerate(LABELS)),label2id={k:i for i,k in enumerate(LABELS)})
    if args.freeze_encoder:
        for p in model.distilbert.parameters():p.requires_grad=False
        for p in model.distilbert.transformer.layer[-1].parameters():p.requires_grad=True
    model.to(device)
    class Tweets(Dataset):
        def __init__(self,df):
            self.enc=tokenizer(df.Text.map(transformer_text).tolist(),max_length=128,truncation=True,padding=False)
            self.labels=df.target.tolist()
        def __len__(self):return len(self.labels)
        def __getitem__(self,i):return {**{k:v[i] for k,v in self.enc.items()},"labels":self.labels[i]}
    trdata,vadata,tedata=Tweets(train),Tweets(val),Tweets(test)
    batch_size=args.batch_size or 16
    collate=DataCollatorWithPadding(tokenizer)
    # Length bucketing reduces wasted padding; each epoch covers every example once.
    def batches(epoch):
        rng=np.random.default_rng(SEED+epoch)
        idx=rng.permutation(len(trdata)).tolist(); result=[]
        for start in range(0,len(idx),batch_size*16):
            group=sorted(idx[start:start+batch_size*16],key=lambda i:len(trdata.enc['input_ids'][i]))
            result.extend(group[j:j+batch_size] for j in range(0,len(group),batch_size))
        rng.shuffle(result)
        return result
    va=DataLoader(vadata,batch_size=batch_size,collate_fn=collate)
    te=DataLoader(tedata,batch_size=batch_size,collate_fn=collate)
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(trainable.values(),lr=2e-5,weight_decay=.01)
    epochs=args.epochs or 3
    steps_per_epoch=len(batches(0))
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=max(1,steps_per_epoch*epochs//10),num_training_steps=steps_per_epoch*epochs)
    def predict(dl):
        model.eval(); predictions=[]; total=0
        with torch.inference_mode():
            for batch in dl:
                out=model(**{k:v.to(device) for k,v in batch.items()})
                predictions.extend(out.logits.softmax(-1).cpu().numpy())
                total+=out.loss.item()*len(batch["labels"])
        return np.array(predictions),total/len(dl.dataset)
    best=float("inf"); path=Path(args.model_dir)/"distilbert";path.mkdir(parents=True,exist_ok=True)
    history=[]; start_epoch=0; completed_step=0; losses=[]
    checkpoint=path/"training_checkpoint.pt"
    identity={"data_sha256":hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),"train_n":len(train),"val_n":len(val),"seed":SEED,"epochs":epochs,"batch_size":batch_size,"freeze_encoder":args.freeze_encoder,"model":model_name,"device":str(device)}
    if args.resume and checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        if state['identity'] != identity:raise ValueError('Checkpoint configuration mismatch; do not resume a different experiment')
        with torch.no_grad():
            for n,p in trainable.items():p.copy_(state['parameters'][n])
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        start_epoch=state['epoch'];completed_step=state['step'];losses=state['losses'];history=state['history'];best=state['best']
        torch.set_rng_state(state['rng'].cpu())
        if device.type=='cuda' and state.get('cuda_rng'):torch.cuda.set_rng_state_all(state['cuda_rng'])
        print(f'Resumed epoch {start_epoch+1} at step {completed_step}/{steps_per_epoch}',flush=True)
    elif checkpoint.exists():raise RuntimeError('Checkpoint exists; use --resume or a fresh --model-dir')
    def save_progress(epoch,step,losses):
        temp=path/'training_checkpoint.tmp'
        torch.save({'identity':identity,'epoch':epoch,'step':step,'losses':losses,'history':history,'best':best,
                    'parameters':{n:p.detach().cpu() for n,p in trainable.items()},'optimizer':optimizer.state_dict(),
                    'scheduler':scheduler.state_dict(),'rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []},temp)
        os.replace(temp,checkpoint)
    steps_this_run=0
    for epoch in range(start_epoch,epochs):
        model.train()
        if args.freeze_encoder:
            model.distilbert.embeddings.eval()
            for layer in model.distilbert.transformer.layer[:-1]:layer.eval()
        for step,indices in enumerate(batches(epoch),1):
            if epoch==start_epoch and step<=completed_step:continue
            batch=collate([trdata[i] for i in indices]);optimizer.zero_grad(set_to_none=True)
            out=model(**{k:v.to(device) for k,v in batch.items()})
            out.loss.backward();torch.nn.utils.clip_grad_norm_(trainable.values(),1.0);optimizer.step();scheduler.step()
            losses.append(float(out.loss.item()));steps_this_run+=1
            if step%20==0 or step==steps_per_epoch:
                print(f"Epoch {epoch+1}: {step}/{steps_per_epoch} loss={np.mean(losses[-20:]):.4f}",flush=True)
                save_progress(epoch,step,losses)
            if args.max_steps and steps_this_run>=args.max_steps:
                save_progress(epoch,step,losses)
                print('Paused safely; resume this experiment with --resume',flush=True)
                return None
        probs,loss=predict(va)
        history.append({"epoch":epoch+1,"train_loss":float(np.mean(losses)),"validation_loss":float(loss),"validation_accuracy":float((probs.argmax(1)==val.target.to_numpy()).mean())})
        print(history[-1],flush=True)
        if loss < best:
            best=loss;model.save_pretrained(path);tokenizer.save_pretrained(path)
        losses=[];completed_step=0;save_progress(epoch+1,0,losses)
    model=AutoModelForSequenceClassification.from_pretrained(path).to(device)
    p,_=predict(te)
    result=evaluate(test.target,p,"distilbert",args.report_dir,{"train_n":len(train),"val_n":len(val),"epochs":epochs,"seed":SEED,"device":str(device),"mode":"full" if args.limit_train is None else "subset","freeze_encoder":args.freeze_encoder,"history":history})
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([x['epoch'] for x in history],[x['train_loss'] for x in history],label='Training');axes[0].plot([x['epoch'] for x in history],[x['validation_loss'] for x in history],label='Validation');axes[0].set_title('Loss');axes[0].legend()
    axes[1].plot([x['epoch'] for x in history],[x['validation_accuracy'] for x in history]);axes[1].set_title('Validation accuracy')
    for ax in axes:ax.set_xlabel('Epoch')
    fig.tight_layout();fig.savefig(Path(args.report_dir)/'distilbert_history.png',dpi=150);plt.close(fig)
    checkpoint.unlink(missing_ok=True)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="data/Corona_NLP_train.csv")
    parser.add_argument("--model",choices=["lstm","rnn","distilbert","profile"],default="lstm")
    parser.add_argument("--model-dir",default="models");parser.add_argument("--report-dir",default="reports")
    parser.add_argument("--epochs",type=int);parser.add_argument("--batch-size",type=int);parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--limit-train",type=int);parser.add_argument("--limit-val",type=int)
    parser.add_argument("--freeze-encoder",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Continue the identical transformer experiment from a local checkpoint")
    parser.add_argument("--max-steps",type=int,help="Pause safely after this many transformer optimizer steps")
    args=parser.parse_args()
    if args.model=="profile": print(json.dumps(dataset_report(args.data,args.report_dir),indent=2));return
    _,_,train,val,test=get_splits(args.data)
    train=subset(train,args.limit_train);val=subset(val,args.limit_val)
    print(f"train={len(train)} val={len(val)} test={len(test)}",flush=True)
    result=train_transformer(train,val,test,args) if args.model=="distilbert" else train_recurrent(train,val,test,args)
    if result is not None: print({k:result[k] for k in ("model","accuracy","macro_precision","macro_recall","macro_f1","test_n")},flush=True)
if __name__=="__main__":main()
