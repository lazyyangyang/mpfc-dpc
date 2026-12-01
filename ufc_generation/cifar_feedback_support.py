"""Preregistered CIFAR DPC optimization study. All outputs isolated from source.

12 arms x 2 datasets x 3 generation seeds x 3 student seeds = 216 evaluations.
IPC=10 UFC expanded budget; generation 1,000 steps; student 80 epochs.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ['WANDB_MODE']='disabled'
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import sys, math, random, json, time, csv, hashlib, subprocess, argparse, traceback, fcntl
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv
from torchvision import transforms as tr
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'dpc_optimization_20260908'
sys.path[:0]=[str(ROOT/'models'),str(ROOT/'ufc_generation')]
from mobilenetv2 import MobileNetV2_cifar10,MobileNetV2_cifar100
from efficientnet import EfficientNetB0_cifar10,EfficientNetB0_cifar100
from shufflenet import ShuffleNetG2_cifar10,ShuffleNetG2_cifar100
from utils import BNFeatureHook

ARMS={
 'legacy_step':dict(mode='step',render=False,select=False),
 'legacy_cosine':dict(mode='cosine',render=False,select=False),
 'render_step':dict(mode='step',render=True,select=False),
 'fixed_step':dict(mode='step',render=True,select=True),
 'fixed_easy':dict(mode='easy',render=True,select=True),
 'fixed_hard':dict(mode='hard',render=True,select=True),
 'adaptive':dict(mode='adaptive',render=True,select=True),
 'plateau_step':dict(mode='step',render=True,select=True,plateau=True),
 'adaptive_plateau':dict(mode='adaptive',render=True,select=True,plateau=True),
 'shuffled':dict(mode='replay',render=True,select=True,plateau=True),
 'feature_easy':dict(mode='easy',render=True,select=True,feature=True),
 'feature_adaptive_plateau':dict(mode='adaptive',render=True,select=True,plateau=True,feature=True),
}
GEN_SEEDS=[9301,9302,9303]; STUDENT_SEEDS=[9401,9402,9403]
STEPS=1000

def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)

def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)

def config(ds):
    if ds=='cifar10':return 10,(.4914,.4822,.4465),(.2023,.1994,.2010),'cifar-10','c10'
    return 100,(.5071,.4867,.4408),(.2675,.2565,.2761),'cifar-100','c100'

def render(x,ds):
    _,mean,std,_,_=config(ds)
    lo=torch.tensor([-m/s for m,s in zip(mean,std)],device=x.device)[None,:,None,None]
    hi=torch.tensor([(1-m)/s for m,s in zip(mean,std)],device=x.device)[None,:,None,None]
    return torch.maximum(torch.minimum(x,hi),lo)

def load_teacher(ds,idx):
    c,_,_,folder,_=config(ds)
    constructors=[lambda:tv.models.resnet18(num_classes=c),
      MobileNetV2_cifar10 if c==10 else MobileNetV2_cifar100,
      EfficientNetB0_cifar10 if c==10 else EfficientNetB0_cifar100,
      ShuffleNetG2_cifar10 if c==10 else ShuffleNetG2_cifar100]
    m=constructors[idx]()
    if idx==0:m.conv1=nn.Conv2d(3,64,3,1,1,bias=False);m.maxpool=nn.Identity()
    name=['resnet18','mobilenetV2','efficientnet','shufflenet'][idx]
    ckpt=torch.load(ROOT/'pretrained'/folder/f'{name}_E200/ckpt.pth',map_location='cpu')
    m.load_state_dict({k.removeprefix('module.'):v for k,v in ckpt['state_dict'].items()},strict=True)
    m=m.cuda().eval().requires_grad_(False)
    hooks=[BNFeatureHook(v) for v in m.modules() if isinstance(v,nn.BatchNorm2d)]
    # Match the source's omission of EfficientNet's second BN regularizer.
    if idx==2 and len(hooks)>1:hooks.pop(1).close()
    linear=[v for v in m.modules() if isinstance(v,nn.Linear)][-1]
    m.audit_feature=None
    def capture(layer,inputs):m.audit_feature=inputs[0].flatten(1)
    m.audit_handle=linear.register_forward_pre_hook(capture)
    return m,hooks

def bn(hooks):return sum(h.r_feature*(10 if i==0 else 1) for i,h in enumerate(hooks))

def mpfc_losses(x,base):
    # FDC, FDA, FGP, in the original order; original weights unchanged.
    a=x.mean((2,3));b=base.mean((2,3))
    return [1-(a@a.T).mean(),1-F.cosine_similarity(a,b,dim=1).mean(),.5*torch.cdist(a,b).mean()]

def feature_terms(z,prototypes):
    z=F.normalize(z,dim=1);p=F.normalize(prototypes,dim=1)
    direction=(1-(z*p).sum(1)).mean()
    contrast=F.cross_entropy(z@p.T/.2,torch.arange(len(z),device=z.device))
    geometry=(z@z.T-p@p.T).square().mean()
    # Class-conditional prototype matching; NOT intra-class diversity estimation.
    return [direction,contrast,geometry]

def draw(x,s,rng):
    # Exact torchvision v0.16 crop distribution, but isolated augmentation RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(rng.randrange(2**31))
        i,j,h,w=tr.RandomResizedCrop.get_params(x,(s,1.),(.75,4/3))
    return [i,j,h,w,rng.random()<.5,rng.randint(0,4),rng.randint(0,4)]

def apply_view(x,p):
    i,j,h,w,flip,a,b=p
    v=tr.functional.resized_crop(x,i,j,h,w,(32,32),antialias=False)
    if flip:v=v.flip(-1)
    return torch.roll(v,(a,b),(2,3))

def learning_rates(n,plateau):
    t=np.arange(n)/n
    old=.125*(1+np.cos(np.pi*t))
    if not plateau:return old
    out=np.where(t<.8,1.,.5*(1+np.cos(np.pi*np.clip((t-.8)/.2,0,1))))
    return out*(old.sum()/out.sum())

def real_subset(ds,offset,count):
    c,mean,std,_,_=config(ds)
    data=getattr(tv.datasets,'CIFAR10' if c==10 else 'CIFAR100')(str(ROOT/'data'),train=True,download=False,
       transform=tr.Compose([tr.ToTensor(),tr.Normalize(mean,std)]))
    yy=np.array(data.targets); ids=np.concatenate([np.flatnonzero(yy==i)[offset:offset+count] for i in range(c)])
    return torch.stack([data[int(i)][0] for i in ids]),torch.tensor(yy[ids],dtype=torch.long)

def calibrate(ds,idx,m):
    dest=OUT/'calibration'/f'{ds}_teacher{idx}.json'
    if dest.exists():return json.loads(dest.read_text())
    x,y=real_subset(ds,32,100 if ds=='cifar10' else 10)
    clean_correct=0
    with torch.no_grad():
        for k in range(0,len(x),100):clean_correct+=int((m(x[k:k+100].cuda()).argmax(1)==y[k:k+100].cuda()).sum())
    clean_accuracy=clean_correct/len(x)
    grid=[round(1-.05*i,2) for i in range(16)]
    records=[]
    for s in grid:
        rng=random.Random(9500);correct=total=0
        with torch.no_grad():
            for k in range(0,len(x),100):
                v=x[k:k+100].cuda();labels=y[k:k+100].cuda()
                for _ in range(4):
                    # Calibrate the complete augmentation including flip/jitter.
                    p=draw(v,s,rng); pred=m(apply_view(v,p))
                    correct+=int((pred.argmax(1)==labels).sum());total+=len(labels)
        records.append({'scale':s,'accuracy':correct/total})
    full=clean_accuracy;floor=1.
    for r in records[1:]:
        if r['accuracy']<.9*full:break
        floor=r['scale']
    result={'dataset':ds,'teacher':idx,'floor':floor,'retention_ratio':.9,'records':records,
      'clean_accuracy':clean_accuracy,'easy_augmentation_meets_threshold':records[0]['accuracy']>=.9*full,
      'subset':'class-balanced training images starting at per-class offset 32; no test images'}
    write_json(dest,result);return result

def prototypes_for(ds,m):
    c=config(ds)[0];x,_=real_subset(ds,0,32);features=[]
    with torch.no_grad():
        for k in range(0,len(x),100):m(x[k:k+100].cuda());features.append(F.normalize(m.audit_feature,dim=1).cpu())
    return F.normalize(torch.cat(features).reshape(c,32,-1).mean(1),dim=1).cuda()

def fixed_metrics(m,hooks,x,targets,views):
    with torch.no_grad():
        logits=m(x); clean=float((logits.argmax(1)==targets).float().mean());clean_ce=float(F.cross_entropy(logits,targets))
        ces=[];bns=[];acc=[]
        for p in views:
            logits=m(apply_view(x,p));ces.append(float(F.cross_entropy(logits,targets)));bns.append(float(bn(hooks)))
            acc.append(float((logits.argmax(1)==targets).float().mean()))
    return {'clean_acc':clean,'clean_ce':clean_ce,'aug_acc':float(np.mean(acc)),'ce':float(np.mean(ces)),'bn':float(np.mean(bns))}

def save_batch(path,x,ds,ipc_id):
    c,mean,std,_,_=config(ds)
    x=x.detach().cpu()
    x=(x*torch.tensor(std)[None,:,None,None]+torch.tensor(mean)[None,:,None,None]).clamp(0,1)
    for i in range(c):
        p=path/f'new{i:03d}'/f'class{i:03d}_id{ipc_id:03d}.jpg';p.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray((x[i].numpy().transpose(1,2,0)*255).astype(np.uint8)).save(p)
