"""Reproduction future des expériences Animals-10 (aucun entraînement au simple import).

Exécuter depuis la racine : python scripts/run_experiment.py --help.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
CLASSES = ['cane','cavallo','elefante','farfalla','gallina','gatto','mucca','pecora','ragno','scoiattolo']
MEAN, STD = (.485,.456,.406), (.229,.224,.225)
CONFIG = {
    "A1": {"family":"CNN", "optimizer":"SGD", "lr":.01, "momentum":.9},
    "A2": {"family":"CNN", "optimizer":"Adam", "lr":.001},
    "B1": {"family":"ResNet18", "optimizer":"SGD", "lr":.01, "momentum":.9},
    "B2": {"family":"ResNet18", "optimizer":"Adam", "lr":.001},
}
WEIGHT_DECAY=1e-4
PREPROCESS={"image_size":224,"resize":256,"mean":MEAN,"std":STD,
            "train_crop_scale":[.8,1.],"horizontal_flip":True}

class CNNFromScratch(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        layers=[]
        for a,b in [(3,32),(32,64),(64,128)]:
            layers += [nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)]
        self.features=nn.Sequential(*layers)
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(128*28*28,256),
                                     nn.ReLU(),nn.Dropout(.5),nn.Linear(256,num_classes))
    def forward(self,x):
        return self.classifier(self.features(x))

class ResNet18Transfer(nn.Module):
    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()
        self.backbone=models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        for p in self.backbone.parameters():
            p.requires_grad=False
        self.backbone.fc=nn.Sequential(nn.Dropout(.3),nn.Linear(self.backbone.fc.in_features,num_classes))
    def forward(self,x):
        return self.backbone(x)
    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        self.backbone.fc.train(mode)
        return self

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def write_csv(path,headers,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)
    tmp.replace(path)

def save_atomic(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def prepare(root, out):
    root=root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    base=datasets.ImageFolder(root)
    if base.classes!=CLASSES or len(base)!=26179:
        raise ValueError(f"Corpus différent du notebook : classes={base.classes}, N={len(base)}")
    targets=np.array(base.targets)
    idx=np.arange(len(base))
    tr,held=train_test_split(idx,test_size=.30,stratify=targets,random_state=SEED)
    va,te=train_test_split(held,test_size=.50,stratify=targets[held],random_state=SEED)
    splits={"train":tr,"val":va,"test":te}
    assert len(set(tr)&set(va))==len(set(tr)&set(te))==len(set(va)&set(te))==0
    assert set(np.concatenate([tr,va,te]))==set(idx)
    rows=[]
    for split,indices in splits.items():
        for i in indices:
            p,y=base.samples[int(i)]
            rows.append([Path(p).relative_to(root).as_posix(),y,base.classes[y],split])
        print(split,len(indices))
    artifact=out/"artifacts"
    write_csv(artifact/"split.csv",["relative_path","label","class_name","split"],rows)
    (artifact/"class_to_idx.json").write_text(json.dumps(base.class_to_idx,indent=2)+"\n",encoding="utf-8")
    sha=hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    (artifact/"split_metadata.json").write_text(json.dumps({"seed":SEED,"fingerprint_sha256":sha,
        "dataset_source":"Kaggle alessiocorrado99/animals10","dataset_version":"à renseigner depuis Kaggle",
        "torch":str(torch.__version__),"torchvision":str(torchvision.__version__)},indent=2),encoding="utf-8")
    return base,splits,sha

def loaders(root,base,splits,batch_size,device):
    train_t=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.8,1.)),
        transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    eval_t=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),
        transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    generator=torch.Generator().manual_seed(SEED)
    result={}
    for split,indices in splits.items():
        data=datasets.ImageFolder(root,transform=train_t if split=="train" else eval_t)
        assert data.samples==base.samples
        subset=Subset(data,indices.tolist())
        result[split]=DataLoader(subset,batch_size=batch_size,shuffle=split=="train",
            generator=generator if split=="train" else None,num_workers=0,pin_memory=device.type=="cuda")
    return result,generator

def model_for(name,pretrained):
    return CNNFromScratch() if name.startswith("A") else ResNet18Transfer(pretrained=pretrained)

def optimizer_for(model,name):
    c=CONFIG[name]
    params=[p for p in model.parameters() if p.requires_grad]
    if c["optimizer"]=="SGD":
        return torch.optim.SGD(params,lr=c["lr"],momentum=c["momentum"],weight_decay=WEIGHT_DECAY)
    return torch.optim.Adam(params,lr=c["lr"],weight_decay=WEIGHT_DECAY)

def metrics_epoch(model,loader,device,optimizer=None):
    training=optimizer is not None
    model.train(training)
    criterion=nn.CrossEntropyLoss()
    true,pred=[],[]
    total=0.
    with torch.set_grad_enabled(training):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if training:
                optimizer.zero_grad()
            logits=model(x)
            loss=criterion(logits,y)
            if training:
                loss.backward()
                optimizer.step()
            total+=loss.item()*len(y)
            true.extend(y.detach().cpu().tolist())
            pred.extend(logits.detach().argmax(1).cpu().tolist())
    p,r,f,_=precision_recall_fscore_support(true,pred,labels=list(range(10)),average="macro",zero_division=0)
    return {"loss":total/len(true),"accuracy":float(accuracy_score(true,pred)),
            "precision_macro":float(p),"recall_macro":float(r),"f1_macro":float(f)},true,pred

def capture_rng(generator):
    npstate=np.random.get_state()
    return {"python":random.getstate(),"numpy":[npstate[0],npstate[1].tolist(),int(npstate[2]),int(npstate[3]),float(npstate[4])],
        "torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader":generator.get_state()}

def restore_rng(state,generator):
    random.setstate(state["python"])
    n=state["numpy"];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"] and len(state["cuda"])==torch.cuda.device_count():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    generator.set_state(state["loader"].cpu())

def check_ckpt(ckpt,name,sha):
    if ckpt["experiment"]!=name or ckpt["split_fingerprint"]!=sha:
        raise ValueError("Checkpoint incompatible (expérience ou partition).")

def save_history(out,name,history):
    headers=["epoch","phase","loss","accuracy","precision_macro","recall_macro","f1_macro"]
    rows=[[r["epoch"],phase,*[r[phase][k] for k in headers[2:]]] for r in history for phase in ("train","val")]
    write_csv(out/"results"/f"history_{name}_new.csv",headers,rows)

def train(args,base,splits,sha,device):
    name=args.experiment
    out=args.output_dir
    ckdir=out/"checkpoints"
    last=ckdir/f"last_{name}.pth"
    best_path=ckdir/f"best_model_{name}.pth"
    if not args.resume and (last.exists() or best_path.exists()):
        raise FileExistsError("Checkpoint déjà présent. Utiliser --resume ou un nouveau --output-dir.")
    if args.resume and not last.exists():
        raise FileNotFoundError(last)
    dl,generator=loaders(args.data_root,base,splits,args.batch_size,device)
    seed_all()
    model=model_for(name,pretrained=not args.resume).to(device)
    generator.manual_seed(SEED)
    optimizer=optimizer_for(model,name)
    start,best,history,elapsed=0,-1.,[],0.
    if args.resume:
        ckpt=torch.load(last,map_location="cpu",weights_only=True)
        check_ckpt(ckpt,name,sha)
        if ckpt["batch_size"]!=args.batch_size:
            raise ValueError("Batch size incompatible avec la reprise.")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start,best,history,elapsed=ckpt["epoch"],ckpt["best_val_f1"],ckpt["history"],ckpt["elapsed_seconds"]
        restore_rng(ckpt["rng"],generator)
        if not best_path.exists():
            raise FileNotFoundError("Le meilleur checkpoint doit être conservé avec le dernier.")
        print("Reprise après époque",start)
    t=time.monotonic()
    for epoch in range(start+1,args.epochs+1):
        tr,_,_=metrics_epoch(model,dl["train"],device,optimizer)
        va,_,_=metrics_epoch(model,dl["val"],device)
        history.append({"epoch":epoch,"train":tr,"val":va})
        improved=va["f1_macro"]>best
        if improved: best=va["f1_macro"]
        state={"experiment":name,"config":CONFIG[name],"model_state_dict":model.state_dict(),
            "optimizer_state_dict":optimizer.state_dict(),"epoch":epoch,"best_val_f1":best,
            "history":history,"elapsed_seconds":elapsed+time.monotonic()-t,"rng":capture_rng(generator),
            "class_to_idx":base.class_to_idx,"preprocess":PREPROCESS,"batch_size":args.batch_size,
            "weight_decay":WEIGHT_DECAY,"seed":SEED,"split_fingerprint":sha}
        if improved: save_atomic(state,best_path)
        save_atomic(state,last)
        save_history(out,name,history)
        print(f"{name} époque {epoch}/{args.epochs} : F1 val={va['f1_macro']:.4f} | sauvegardé",flush=True)
    print("Terminé. Conserver le dossier checkpoints localement et le télécharger avant de fermer la session.")

def test(args,base,splits,sha,device):
    name=args.experiment
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if "model_state_dict" in ckpt:
        check_ckpt(ckpt,name,sha)
        if ckpt["class_to_idx"]!=base.class_to_idx:
            raise ValueError("Les étiquettes du checkpoint diffèrent du corpus.")
        state=ckpt["model_state_dict"]
    else:
        # Format historique : seuls les poids sont disponibles.
        print("Checkpoint historique sans métadonnées : vérifier sa provenance et sa partition.")
        state=ckpt
    model=model_for(name,pretrained=False).to(device)
    model.load_state_dict(state,strict=True)
    dl,_=loaders(args.data_root,base,splits,args.batch_size,device)
    met,true,pred=metrics_epoch(model,dl["test"],device)
    out=args.output_dir/"results"/f"test_{name}_new"
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(met,indent=2),encoding="utf-8")
    report=classification_report(true,pred,labels=list(range(10)),target_names=CLASSES,output_dict=True,zero_division=0)
    (out/"classification_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    cm=confusion_matrix(true,pred,labels=list(range(10)))
    write_csv(out/"confusion_matrix.csv",["true/pred",*CLASSES],[[CLASSES[i],*row] for i,row in enumerate(cm)])
    fig,ax=plt.subplots(figsize=(10,9))
    ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(ax=ax,xticks_rotation=45,colorbar=False)
    fig.tight_layout();fig.savefig(out/"confusion_matrix.png",dpi=150);plt.close(fig)
    rows=[]
    for idx,y,p in zip(splits["test"],true,pred):
        path=Path(base.samples[int(idx)][0]).relative_to(args.data_root.resolve()).as_posix()
        rows.append([path,CLASSES[y],CLASSES[p],int(y==p)])
    write_csv(out/"predictions.csv",["relative_path","true_class","predicted_class","correct"],rows)
    errors=[(i,y,p) for i,y,p in zip(splits["test"],true,pred) if y!=p][:5]
    if errors:
        fig,axes=plt.subplots(1,len(errors),figsize=(3*len(errors),3),squeeze=False)
        for ax,(i,y,p) in zip(axes.ravel(),errors):
            img,_=base[int(i)]
            ax.imshow(img);ax.set_title(f"Vrai : {CLASSES[y]}\nPrédit : {CLASSES[p]}");ax.axis("off")
        fig.tight_layout();fig.savefig(out/"five_errors.png",dpi=150);plt.close(fig)
    print(json.dumps(met,indent=2));print("Les erreurs affichées restent à commenter visuellement.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","train","test"])
    p.add_argument("--data-root",required=True,type=Path,help="Dossier raw-img")
    p.add_argument("--output-dir",type=Path,default=Path("."))
    p.add_argument("--experiment",choices=list(CONFIG))
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    if a.action in ("train","test") and not a.experiment: p.error("--experiment est obligatoire")
    if a.action=="test" and (not a.checkpoint or not a.checkpoint.is_file()):
        p.error("Un fichier --checkpoint existant est obligatoire pour le test.")
    if a.epochs<1 or a.batch_size<1: p.error("epochs et batch-size doivent être positifs")
    a.data_root=a.data_root.resolve();a.output_dir=a.output_dir.resolve()
    d=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    if a.action!="prepare" and d.type=="cuda" and not torch.cuda.is_available():
        p.error("GPU CUDA indisponible.")
    seed_all()
    base,splits,sha=prepare(a.data_root,a.output_dir)
    if a.action=="train": train(a,base,splits,sha,d)
    elif a.action=="test": test(a,base,splits,sha,d)

if __name__=="__main__":
    main()
