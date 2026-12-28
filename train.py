"""Train, tune using validation and evaluate final models on held-out test."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import QueryNet, vocabulary, encode

ROOT=Path(__file__).resolve().parent
ART=ROOT/'results'; DATA=ROOT/'dataset'; MODELS=ROOT/'models'; RUNS=ART/'runs'; SEED=42; SIZE=24

def load_split(name,vocab,labels):
    df=pd.read_csv(DATA/f'{name}.csv')
    x=torch.tensor([encode(t,vocab,SIZE) for t in df.text],dtype=torch.long)
    y=torch.tensor([labels.index(t) for t in df.label],dtype=torch.long)
    return TensorDataset(x,y)

def evaluate(model,loader,criterion,device):
    model.eval(); total=0.; truth=[]; preds=[]
    with torch.no_grad():
        for x,y in loader:
            logits=model(x.to(device)); total+=criterion(logits,y.to(device)).item()*len(y)
            truth.extend(y.tolist()); preds.extend(logits.argmax(1).cpu().tolist())
    return {'loss':total/len(truth),'accuracy':accuracy_score(truth,preds),'macro_f1':f1_score(truth,preds,average='macro',zero_division=0)},truth,preds

def run(kind,dropout,lr,epochs,ds,vocab,labels,device,threads,tag):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model=QueryNet(kind,len(vocab)+2,len(labels),dropout=dropout).to(device)
    weight=compute_class_weight('balanced',classes=np.arange(len(labels)),y=ds[0].tensors[1].numpy())
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(weight,dtype=torch.float32,device=device))
    optim=torch.optim.Adam(model.parameters(),lr=lr)
    loaders=[DataLoader(d,batch_size=256,shuffle=(i==0),generator=torch.Generator().manual_seed(SEED)) for i,d in enumerate(ds)]
    history=[]; best=-1; state=None; start=time.monotonic()
    for epoch in range(epochs):
        model.train(); n=0; loss_sum=0; correct=0
        for x,y in loaders[0]:
            x,y=x.to(device),y.to(device); optim.zero_grad(); logits=model(x)
            loss=criterion(logits,y); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); optim.step()
            loss_sum+=loss.item()*len(y); n+=len(y); correct+=(logits.argmax(1)==y).sum().item()
        val,_,_=evaluate(model,loaders[1],criterion,device)
        row={'epoch':epoch+1,'train_loss':loss_sum/n,'train_accuracy':correct/n,**{'val_'+k:v for k,v in val.items()}}
        history.append(row); print(tag,row,flush=True)
        if val['macro_f1']>best:
            best=val['macro_f1']; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    return {'kind':kind,'tag':tag,'dropout':dropout,'lr':lr,'history':history,'best_val_macro_f1':best,'seconds':round(time.monotonic()-start,2),'parameters':sum(p.numel() for p in model.parameters()),'state':state}

def setup(threads=4):
    ART.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True); RUNS.mkdir(exist_ok=True)
    torch.set_num_threads(threads)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=pd.read_csv(DATA/'train.csv')
    labels=sorted(train.label.unique().tolist()); vocab=vocabulary(train.text)
    ds=[load_split(s,vocab,labels) for s in ['train','valid','test']]
    return ds,vocab,labels,device

def save_baseline(kind, epochs=3, threads=4):
    ds,vocab,labels,device=setup(threads)
    result=run(kind,.2,.003,epochs,ds,vocab,labels,device,threads,kind+' baseline')
    torch.save(result,RUNS/f'{kind.lower()}_baseline.pt')
    return {k:v for k,v in result.items() if k!='state'}

def finish_training(epochs=3, threads=4):
    ds,vocab,labels,device=setup(threads)
    runs=[torch.load(RUNS/f'{kind.lower()}_baseline.pt',map_location='cpu',weights_only=True)
          for kind in ['LSTM','GRU']]
    winner=max(runs,key=lambda r:r['best_val_macro_f1'])
    runs.append(run(winner['kind'],.35,.002,epochs,ds,vocab,labels,device,threads,winner['kind']+' tuning'))
    (MODELS/'metadata.json').write_text(json.dumps({'vocab':vocab,'labels':labels,'max_len':SIZE},ensure_ascii=False))
    finalize(runs,ds,vocab,labels,device)

def main(epochs=3,threads=4):
    for kind in ['LSTM','GRU']: save_baseline(kind,epochs,threads)
    finish_training(epochs,threads)

def finalize(runs, ds, vocab, labels, device):
    results={}
    for kind in ['LSTM','GRU']:
        selected=max((r for r in runs if r['kind']==kind),key=lambda r:r['best_val_macro_f1'])
        model=QueryNet(kind,len(vocab)+2,len(labels),dropout=selected['dropout']).to(device)
        model.load_state_dict(selected['state'])
        criterion=nn.CrossEntropyLoss()
        metrics,y,p=evaluate(model,DataLoader(ds[2],batch_size=256),criterion,device)
        report=classification_report(y,p,labels=list(range(len(labels))),target_names=labels,output_dict=True,zero_division=0)
        cm=confusion_matrix(y,p,labels=list(range(len(labels))))
        torch.save({'state_dict':selected['state'],'kind':kind,'dropout':selected['dropout']},MODELS/f'{kind.lower()}.pt')
        results[kind]={**metrics,'weighted_f1':report['weighted avg']['f1-score'],'report':report,'confusion_matrix':cm.tolist(),
                       'selected_run':selected['tag'],'best_val_macro_f1':selected['best_val_macro_f1'],'parameters':selected['parameters'],'training_seconds':selected['seconds']}
        fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(cm,cmap='Greens'); fig.colorbar(im,ax=ax)
        ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels,xlabel='Prediksi',ylabel='Aktual',title=f'Confusion matrix {kind}')
        plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
        for i in range(len(labels)):
            for j in range(len(labels)): ax.text(j,i,cm[i,j],ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(ART/f'confusion_{kind.lower()}.png',dpi=140); plt.close(fig)
    histories=[{k:v for k,v in r.items() if k!='state'} for r in runs]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for r in histories:
        h=pd.DataFrame(r['history']); axes[0].plot(h.epoch,h.val_macro_f1,marker='o',label=r['tag']); axes[1].plot(h.epoch,h.val_loss,marker='o',label=r['tag'])
    for ax,title in zip(axes,['Validation Macro-F1','Validation Loss']): ax.set(xlabel='Epoch',title=title); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ART/'learning_curves.png',dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(2)
    for i,key in enumerate(['accuracy','macro_f1','weighted_f1']): ax.bar(x+(i-1)*.23,[results[k][key] for k in results],width=.23,label=key)
    ax.set_xticks(x,list(results)); ax.set_ylim(0,1); ax.legend(); fig.tight_layout(); fig.savefig(ART/'comparison.png',dpi=140); plt.close(fig)
    (ART/'metrics.json').write_text(json.dumps({'models':results,'runs':histories,'recommended_model':max(results,key=lambda k:results[k]['best_val_macro_f1']),'test_rows':len(ds[2]),'device':str(device)},indent=2))
    print({k:{m:round(v[m],4) for m in ['accuracy','macro_f1']} for k,v in results.items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--epochs',type=int,default=3); parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args(); main(args.epochs,args.threads)
