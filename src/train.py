"""Train/evaluate a compact CNN for brain MRI classification."""
import argparse, json, os, random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

IMG_SIZE=64

class BrainMRI_CNN(nn.Module):
    def __init__(self,num_classes=4):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,8,3,padding=1,bias=False),nn.BatchNorm2d(8),nn.ReLU(inplace=True),nn.MaxPool2d(2),
            nn.Conv2d(8,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,1)))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Dropout(.25),nn.Linear(64,32),nn.ReLU(inplace=True),nn.Linear(32,num_classes))
    def forward(self,x): return self.classifier(self.features(x))

class CachedMRI(Dataset):
    """Load and resize images once to reduce repeated disk/PIL overhead."""
    def __init__(self,folder,augment=False):
        self.base=Path(folder); self.classes=sorted([p.name for p in self.base.iterdir() if p.is_dir()])
        self.class_to_idx={c:i for i,c in enumerate(self.classes)}
        self.samples=[]; self.images=[]; self.labels=[]
        for c in self.classes:
            for p in sorted((self.base/c).glob('*')):
                if p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}: continue
                try:
                    with Image.open(p) as im:
                        im=im.convert('RGB').resize((IMG_SIZE,IMG_SIZE))
                        arr=np.asarray(im,dtype=np.uint8)
                    self.images.append(arr); self.labels.append(self.class_to_idx[c]); self.samples.append((str(p),self.class_to_idx[c]))
                except Exception as e: print('Skipping unreadable image:',p,e)
        self.images=np.stack(self.images); self.labels=np.asarray(self.labels,dtype=np.int64); self.augment=augment
        print(f'Cached {len(self.images)} images from {folder}')
    def __len__(self): return len(self.labels)
    def __getitem__(self,i):
        x=torch.from_numpy(self.images[i].copy()).permute(2,0,1).float()/255.0
        x=(x-.5)/.5
        if self.augment:
            if random.random()< 0.5: x=torch.flip(x,[2])
        return x,int(self.labels[i])

def seed_everything(seed): random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def run_eval(model,loader,device,criterion=None):
    model.eval(); ys=[];ps=[];loss_sum=0
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device);y=y.to(device);logits=model(x)
            if criterion:loss_sum+=criterion(logits,y).item()*x.size(0)
            ps.extend(logits.argmax(1).cpu().numpy());ys.extend(y.cpu().numpy())
    return ys,ps,loss_sum/len(loader.dataset) if criterion else None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/processed');ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=128);ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--subset-fraction',type=float,default=1.0)
    ap.add_argument('--output',default='models/brain_mri_cnn_expA.pth');ap.add_argument('--resume',action='store_true');args=ap.parse_args();seed_everything(args.seed)
    torch.set_num_threads(min(4,torch.get_num_threads()));device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds=CachedMRI(os.path.join(args.data,'train'),augment=True);val_ds=CachedMRI(os.path.join(args.data,'val'));test_ds=CachedMRI(os.path.join(args.data,'test'))
    classes=train_ds.classes
    if val_ds.classes!=classes or test_ds.classes!=classes:raise ValueError('Class order differs between splits')
    if args.subset_fraction<1:
        idx=np.arange(len(train_ds));y=train_ds.labels
        chosen,unused=train_test_split(idx,train_size=args.subset_fraction,random_state=args.seed,stratify=y)
        train_ds=Subset(train_ds,chosen)
        print(f'Training subset: {len(train_ds)} / {len(idx)}')
    loaders={'train':DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0),
             'val':DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0),
             'test':DataLoader(test_ds,batch_size=args.batch_size,shuffle=False,num_workers=0)}
    model=BrainMRI_CNN(len(classes)).to(device);criterion=nn.CrossEntropyLoss()
    if args.resume and os.path.exists(args.output):
        saved=torch.load(args.output,map_location=device,weights_only=False);model.load_state_dict(saved['state_dict']);print('Resumed from checkpoint:',args.output)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    history={'train_loss':[],'train_accuracy':[],'val_loss':[],'val_accuracy':[]};best=float('inf');patience=3;bad=0
    os.makedirs(os.path.dirname(args.output) or '.',exist_ok=True);os.makedirs('outputs',exist_ok=True)
    for epoch in range(args.epochs):
        model.train();loss_sum=0;correct=0;total=0
        for x,y in loaders['train']:
            x=x.to(device);y=y.to(device);optimizer.zero_grad();logits=model(x);loss=criterion(logits,y);loss.backward();optimizer.step()
            loss_sum+=loss.item()*x.size(0);correct+=(logits.argmax(1)==y).sum().item();total+=y.size(0)
        tr_loss=loss_sum/total;tr_acc=correct/total;vy,vp,vl=run_eval(model,loaders['val'],device,criterion);va=accuracy_score(vy,vp)
        for k,v in [('train_loss',tr_loss),('train_accuracy',tr_acc),('val_loss',vl),('val_accuracy',va)]:history[k].append(float(v))
        print(f'Epoch {epoch+1}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | val loss {vl:.4f} acc {va:.4f}',flush=True)
        if vl<best:
            best=vl;bad=0;torch.save({'state_dict':model.state_dict(),'classes':classes,'image_size':IMG_SIZE,'mean':[.5]*3,'std':[.5]*3,'architecture':'BrainMRI_CNN'},args.output)
        else:
            bad+=1
            if bad>=patience:print('Early stopping.');break
    ck=torch.load(args.output,map_location=device,weights_only=False);model.load_state_dict(ck['state_dict']);yt,yp,_=run_eval(model,loaders['test'],device)
    report=classification_report(yt,yp,target_names=classes,output_dict=True,zero_division=0);cm=confusion_matrix(yt,yp)
    results={'test_accuracy':float(accuracy_score(yt,yp)),'classification_report':report,'confusion_matrix':cm.tolist(),'classes':classes,
             'history':history,'dataset_sizes':{'train':len(loaders['train'].dataset),'val':len(val_ds),'test':len(test_ds)},
             'device':str(device),'model':'BrainMRI_CNN','epochs_completed':len(history['train_loss']),'subset_fraction':args.subset_fraction}
    with open('outputs/evaluation.json','w') as f:json.dump(results,f,indent=2)
    plt.figure();plt.plot(history['train_loss'],label='Train');plt.plot(history['val_loss'],label='Validation');plt.xlabel('Epoch');plt.ylabel('Loss');plt.legend();plt.tight_layout();plt.savefig('outputs/loss_curve.png',dpi=150);plt.close()
    plt.figure(figsize=(6,5));plt.imshow(cm,cmap='Blues');plt.title('Test confusion matrix');plt.xlabel('Predicted');plt.ylabel('True');plt.xticks(range(len(classes)),classes,rotation=30);plt.yticks(range(len(classes)),classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):plt.text(j,i,str(cm[i,j]),ha='center',va='center')
    plt.colorbar();plt.tight_layout();plt.savefig('outputs/confusion_matrix_expA.png',dpi=150);plt.close()
    print(classification_report(yt,yp,target_names=classes,zero_division=0));print('TEST ACCURACY:',results['test_accuracy'])
if __name__=='__main__':main()
