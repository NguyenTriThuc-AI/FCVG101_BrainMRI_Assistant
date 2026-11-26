"""Clean exact duplicates and create stratified train/validation/test folders.
Keeps the official testing split where possible and removes exact duplicate images
from training that also occur in the official test split to prevent leakage.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, hashlib, json, shutil
from sklearn.model_selection import train_test_split

IMAGE_EXTS={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}

def md5(path):
    h=hashlib.md5()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw', default='data/raw/Dataset')
    p.add_argument('--out', default='data/processed')
    p.add_argument('--val-size',type=float,default=0.2)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    raw=Path(args.raw); out=Path(args.out)
    if not raw.exists(): raise FileNotFoundError(f'Raw dataset not found: {raw}')
    grouped=defaultdict(list)
    for f in raw.rglob('*'):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
            parts=f.relative_to(raw).parts
            if len(parts)<3: continue
            split,cls=parts[0],parts[1]
            grouped[md5(f)].append((f,split,cls))
    train_by_class=defaultdict(list); test_by_class=defaultdict(list)
    removed={'train_duplicate_or_test_leakage':0,'test_duplicate':0}
    for digest, entries in grouped.items():
        tests=sorted([e for e in entries if e[1].lower()=='testing'],key=lambda e:str(e[0]))
        trains=sorted([e for e in entries if e[1].lower()=='training'],key=lambda e:str(e[0]))
        if tests:
            keep=tests[0]
            test_by_class[keep[2]].append(keep[0])
            removed['test_duplicate'] += max(0,len(tests)-1)
            removed['train_duplicate_or_test_leakage'] += len(trains)
        elif trains:
            keep=trains[0]
            train_by_class[keep[2]].append(keep[0])
            removed['train_duplicate_or_test_leakage'] += max(0,len(trains)-1)
    # Stratified split from deduplicated official training data.
    classes=sorted(set(train_by_class)|set(test_by_class))
    if out.exists(): shutil.rmtree(out)
    for split in ('train','val','test'):
        for cls in classes: (out/split/cls).mkdir(parents=True,exist_ok=True)
    split_counts=Counter()
    for cls in classes:
        paths=train_by_class[cls]
        labels=[cls]*len(paths)
        tr,va=train_test_split(paths,test_size=args.val_size,random_state=args.seed,stratify=labels)
        for split,items in [('train',tr),('val',va)]:
            for src in items:
                dst=out/split/cls/src.name
                shutil.copy2(src,dst); split_counts[(split,cls)]+=1
        for src in test_by_class[cls]:
            shutil.copy2(src,out/'test'/cls/src.name); split_counts[('test',cls)]+=1
    report={'source':str(raw),'output':str(out),'random_seed':args.seed,'validation_fraction':args.val_size,
            'deduplication_policy':'Exact MD5 duplicates: keep one official test image and remove matching training copies; otherwise keep one training copy.',
            'removed_duplicates':removed,'counts':{s:{c:split_counts[(s,c)] for c in classes} for s in ['train','val','test']},
            'total':{s:sum(split_counts[(s,c)] for c in classes) for s in ['train','val','test']}}
    out.parent.mkdir(parents=True,exist_ok=True)
    with open(out/'dataset_report.json','w') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
