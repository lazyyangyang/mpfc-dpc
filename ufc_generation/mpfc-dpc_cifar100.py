"""MPFC-DPC generation for cifar100."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'mpfc_dpc'
T = 1000
GM_EVERY = 5
GM_START = 100
GM_RATIO = .25


def _load_runtime():
    """Load generation dependencies after parsing arguments and selecting a device."""
    global np, torch, nn, F, tv, tr, Image, fcntl
    global MobileNetV2_cifar10, MobileNetV2_cifar100
    global EfficientNetB0_cifar10, EfficientNetB0_cifar100
    global ShuffleNetG2_cifar10, ShuffleNetG2_cifar100, BNFeatureHook
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    import fcntl
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision as tv
    from torchvision import transforms as tr
    from PIL import Image
    sys.path[:0] = [str(ROOT / 'models'), str(ROOT / 'ufc_generation')]
    from mobilenetv2 import MobileNetV2_cifar10, MobileNetV2_cifar100
    from efficientnet import EfficientNetB0_cifar10, EfficientNetB0_cifar100
    from shufflenet import ShuffleNetG2_cifar10, ShuffleNetG2_cifar100
    from utils import BNFeatureHook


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

def write(p,obj):write_json(p,obj)

def status(**fields):
    write(OUT/'STATUS.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),**fields))

def split_data(ds):
    file=OUT/'splits'/f'{ds}.json'
    if file.exists():return json.loads(file.read_text())
    c=config(ds)[0]
    data=getattr(tv.datasets,'CIFAR10' if c==10 else 'CIFAR100')(str(ROOT/'data'),train=True,download=False)
    labels=np.asarray(data.targets);rng=np.random.default_rng(9690);train=[];dev=[]
    for y in range(c):
        ids=np.flatnonzero(labels==y);rng.shuffle(ids)
        dev.extend(ids[:5000//c].tolist());train.extend(ids[5000//c:].tolist())
    assert len(dev)==5000 and len(train)==45000 and not set(dev)&set(train)
    result={'train':sorted(train),'dev':sorted(dev),'split_seed':9690,'official_test_accessed':False}
    write(file,result);return result

def train_bank(ds):
    c,mean,std,_,_=config(ds)
    data=getattr(tv.datasets,'CIFAR10' if c==10 else 'CIFAR100')(str(ROOT/'data'),train=True,download=False)
    ids=split_data(ds)['train'];x=torch.from_numpy(np.asarray(data.data)[ids].copy()).permute(0,3,1,2).float()/255
    x=(x-torch.tensor(mean)[None,:,None,None])/torch.tensor(std)[None,:,None,None]
    y=torch.tensor(np.asarray(data.targets)[ids]);by_class=[torch.where(y==k)[0].numpy() for k in range(c)]
    return x,y,by_class

def student(ds):
    m=tv.models.resnet18(num_classes=config(ds)[0]);m.conv1=nn.Conv2d(3,64,3,1,1,bias=False);m.maxpool=nn.Identity()
    return m.cuda()

def prepare_pool(ds,epochs=5):
    folder=OUT/'proxy_pool'/ds;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():return
    seed_all(9680);m=student(ds)
    torch.save(m.state_dict(),folder/'epoch0.pt')
    x,y,_=train_bank(ds)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=256,shuffle=True,num_workers=0)
    opt=torch.optim.SGD(m.parameters(),lr=.05,momentum=.9,weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    for ep in range(1,epochs+1):
        m.train();correct=total=0
        for xx,yy in loader:
            xx,yy=xx.cuda(),yy.cuda();opt.zero_grad(set_to_none=True)
            # Weak translation/flip; no strong RandomResizedCrop.
            a,b=random.randint(0,8),random.randint(0,8)
            xx=F.pad(xx,(4,4,4,4),mode='reflect')[:,:,a:a+32,b:b+32]
            if random.random()<.5:xx=xx.flip(-1)
            pred=m(xx);loss=F.cross_entropy(pred,yy);loss.backward();opt.step()
            correct+=int((pred.argmax(1)==yy).sum());total+=len(yy)
        scheduler.step()
        if ep in (1,epochs):torch.save(m.state_dict(),folder/f'epoch{ep}.pt')
        print('POOL',ds,ep,'training_accuracy',100*correct/total,flush=True)
    write(folder/'COMPLETE.json',{'epochs':[0,1,epochs],'training_examples':45000,'seed':9680})
    del m,loader,x,y;torch.cuda.empty_cache()

def load_pool(ds):
    models=[]
    for ep in (0,1,5):
        m=student(ds);m.load_state_dict(torch.load(OUT/'proxy_pool'/ds/f'epoch{ep}.pt',map_location='cpu'))
        # BN eval avoids order-dependent buffer updates in the gradient comparison.
        m.eval().requires_grad_(False)
        for name,p in m.named_parameters():
            if name in ('layer4.1.conv2.weight','fc.weight','fc.bias'):p.requires_grad_(True)
        models.append(m)
    return models

def gm_loss(x,ds,teachers,proxy,real_x,real_y,context,teacher_targets_grad=True):
    """Mixed derivative is retained through synthetic images AND teacher targets."""
    params=[p for p in proxy.parameters() if p.requires_grad]
    with torch.backends.cudnn.flags(enabled=False):
        real=proxy(real_x);rloss=F.cross_entropy(real,real_y)
        gr=torch.autograd.grad(rloss,params,create_graph=False)
        xx=render(x,ds)
        a,b,flip,lam,perm=context
        xx=F.pad(xx,(4,4,4,4),mode='reflect')[:,:,a:a+32,b:b+32]
        if flip:xx=xx.flip(-1)
        xx=lam*xx+(1-lam)*xx[perm]
        logits=sum(t(xx) for t in teachers)/len(teachers)
        targets=F.softmax(logits/30.,dim=1)
        if not teacher_targets_grad:targets=targets.detach()
        pred=proxy(xx)
        kl=F.kl_div(F.log_softmax(pred/30.,dim=1),targets,reduction='batchmean')
        gs=torch.autograd.grad(kl,params,create_graph=True)
        # Normalization removes the temperature-induced global gradient scale.
        losses=[];cos=[]
        for s,r in zip(gs,gr):
            sf=s.flatten();rf=r.detach().flatten()
            sn=sf/(sf.norm()+1e-12);rn=rf/(rf.norm()+1e-12)
            losses.append((sn-rn).square().sum());cos.append((sn*rn).sum().detach())
        result=torch.stack(losses).mean()
    return result,{'cosine':float(torch.stack(cos).mean()),'kl':float(kl.detach())}

def gm_context(c,rng):
    return int(rng.integers(0,9)),int(rng.integers(0,9)),bool(rng.integers(2)),float(rng.beta(.8,.8)),torch.tensor(rng.permutation(c),device='cuda')

def optimize(ds,arm,gseed,idx,k,teachers,hooks,pool,bank,n=T):
    c,_,_,_,short=config(ds);base=torch.load(ROOT/'init_images'/short/f'tensor_{k}.pt',map_location='cuda').detach()
    independent=arm=='D_independent';use_gm=arm in ('C_gradient','D_independent')
    seed_all(gseed+idx*10000+k)
    aug_rng=random.Random(gseed+idx*10000+k);gm_rng=np.random.default_rng(gseed+idx*10000+k+661)
    delta=torch.zeros_like(base if independent else base[:1],requires_grad=True)
    opt=torch.optim.Adam([delta],lr=.25,betas=(.5,.9),eps=1e-8)
    y=torch.arange(c,device='cuda');best=float('inf');best_t=-1;best_x=render(base.clone(),ds)
    trace=[];weight=None;gm_calls=0;start=time.time()
    for t in range(n):
        opt.param_groups[0]['lr']=.125*(1+math.cos(math.pi*t/n));opt.zero_grad(set_to_none=True)
        x=base+delta
        if arm=='A_step':scale=1. if t/n<.65 else .08
        else:scale=1.
        view=draw(x,scale,aug_rng)
        logits=teachers[idx](apply_view(x,view))
        base_loss=F.cross_entropy(logits,y)+bn(hooks[idx])+sum(mpfc_losses(x,base))
        extra=torch.zeros((),device='cuda');details={}
        active=use_gm and t>=min(GM_START,max(n//3,1)) and t%GM_EVERY==0
        if active:
            rx,ry,by_class=bank
            ids=np.array([gm_rng.choice(v) for v in by_class]);real_x=rx[ids].cuda();real_y=ry[ids].cuda()
            proxy=pool[gm_calls%len(pool)]
            extra,details=gm_loss(x,ds,teachers,proxy,real_x,real_y,gm_context(c,gm_rng))
            if weight is None:
                bg=torch.autograd.grad(base_loss,delta,retain_graph=True)[0].norm()
                gg=torch.autograd.grad(extra,delta,retain_graph=True)[0].norm()
                if not torch.isfinite(gg) or gg<1e-12:raise RuntimeError('Missing student feedback gradient')
                weight=float((GM_RATIO*bg/(gg+1e-12)).clamp(max=1000))
                if not math.isfinite(weight) or weight<=0:raise RuntimeError('Invalid feedback weight')
                details.update(base_gradient_norm=float(bg),feedback_gradient_norm=float(gg))
            gm_calls+=1
        loss=base_loss+(weight or 0)*extra
        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss {ds} {arm} {t}')
        loss.backward()
        if delta.grad is None or not torch.isfinite(delta.grad).all():raise RuntimeError('Invalid image gradient')
        opt.step()
        # SAME selection rule across all arms. GM alters the update, not this rule.
        if float(base_loss.detach())<best:
            best=float(base_loss.detach());best_t=t;best_x=render(x.detach().clone(),ds)
        if t%50==0 or t==n-1:
            trace.append({'step':t,'base_loss':float(base_loss.detach()),'gm_loss':float(extra.detach()),
               'gm_weight':weight,'best_t':best_t,'delta_norm':float(delta.detach().norm()),**details})
        for m in teachers:m.audit_feature=None
    assert torch.isfinite(best_x).all() and best_x.shape==base.shape
    record={'dataset':ds,'arm':arm,'generation_seed':gseed,'teacher':idx,'init':k,'steps':n,
       'seconds':time.time()-start,'best_t':best_t,'base_best_loss':best,'gm_calls':gm_calls,'gm_weight':weight,
       'selection':'minimum unchanged base objective across stochastic views','trace':trace,
       'pixel_parameter_count':delta.numel(),'expanded_image_count':c,
       'final_projection_gap':float(((base+delta).detach()-render((base+delta).detach(),ds)).norm())}
    return best_x,record

def generate(ds,arm,gseed,ipc=10):
    target=OUT/'synthetic'/ds/f'g{gseed}'/arm
    marker=OUT/'generation_done'/ds/f'g{gseed}'/f'{arm}.json'
    if marker.exists():return target
    c,_,_,_,short=config(ds);ninit=int(ipc/(4/c+1));total=5*ninit
    use_gm=arm in ('C_gradient','D_independent')
    teachers=[];hooks=[]
    for idx in range(4):
        m,h=load_teacher(ds,idx);teachers.append(m);hooks.append(h)
    pool=load_pool(ds) if use_gm else []
    bank=train_bank(ds) if use_gm else None
    for k in range(ninit):save_batch(target,torch.load(ROOT/'init_images'/short/f'tensor_{k}.pt',map_location='cpu'),ds,k)
    for idx in range(4):
        for k in range(ninit):
            path=OUT/'trajectories'/ds/f'g{gseed}'/arm/f'teacher{idx}_init{k}.json';ipc_id=(idx+1)*ninit+k
            if path.exists() and all((target/f'new{y:03d}'/f'class{y:03d}_id{ipc_id:03d}.jpg').exists() for y in range(c)):continue
            x,record=optimize(ds,arm,gseed,idx,k,teachers,hooks,pool,bank)
            save_batch(target,x,ds,ipc_id);write(path,record)
            print('GENERATED',ds,arm,gseed,idx,k,'seconds',round(record['seconds'],1),'gm_calls',record['gm_calls'],flush=True)
    assert [len(list((target/f'new{y:03d}').glob('*.jpg'))) for y in range(c)]==[total]*c
    write(marker,{'arm':arm,'seed':gseed,'ipc_nominal':ipc,'expanded_images_per_class':total,'dataset':ds,
       'budget_note':'D has independent residuals; comparable exported image count, not equivalent UFC compressed parameter budget'})
    for m,hs in zip(teachers,hooks):
        for h in hs:h.close()
        m.audit_handle.remove();m.audit_feature=None
    del teachers,hooks,pool,bank;torch.cuda.empty_cache()
    return target

def main(dataset):
    global OUT
    p = argparse.ArgumentParser(description=f"{dataset}: MPFC-DPC generation")
    p.add_argument("--dataset", choices=[dataset], default=dataset)
    p.add_argument("--ipc", type=int, choices=[10, 50], default=10)
    p.add_argument("--seed", type=int, default=9701)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--device", help="CUDA_VISIBLE_DEVICES value; otherwise preserve environment, default 0")
    p.add_argument("--check", action="store_true", help="Check inputs and show configuration without generating images")
    args = p.parse_args()
    c = 10 if dataset == "cifar10" else 100
    short = "c10" if c == 10 else "c100"
    folder = "cifar-10" if c == 10 else "cifar-100"
    count = int(args.ipc / (4 / c + 1))
    proxy = ROOT / "student_feedback_20260909"
    output = (args.output_dir or ROOT / "outputs" / "mpfc_dpc" / dataset / f"ipc{args.ipc}").resolve()
    required = [ROOT / "init_images" / short / f"tensor_{k}.pt" for k in range(count)]
    required += [ROOT / "pretrained" / folder / f"{name}_E200/ckpt.pth"
                 for name in ("resnet18", "mobilenetV2", "efficientnet", "shufflenet")]
    required += [proxy / "proxy_pool" / dataset / f"epoch{ep}.pt" for ep in (0, 1, 5)]
    required += [proxy / "splits" / f"{dataset}.json"]
    required += ([ROOT / "data/cifar-10-batches-py" / f"data_batch_{i}" for i in range(1, 6)]
                 if c == 10 else [ROOT / "data/cifar-100-python/train"])
    missing = [str(path) for path in required if not path.exists()]
    config = dict(dataset=dataset, ipc=args.ipc, arm="D_independent",
                  seed=args.seed, steps=1000, gm_start=100, gm_every=5,
                  gm_ratio=0.25, exported_images_per_class=5 * count,
                  output_dir=str(output), proxy_source=str(proxy),
                  implementation_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                    for name in (Path(__file__).name,)})
    print(json.dumps(dict(config, missing_inputs=missing), indent=2))
    if missing:
        raise SystemExit("Missing inputs; no generation was started.")
    if args.check:
        return
    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import fcntl
    import shutil
    _load_runtime()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable; no generation was started.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / f"config_g{args.seed}.json"
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise SystemExit("Existing output configuration differs; use a new --output-dir.")
        if not manifest.exists() and any((output / name).exists() for name in ("synthetic", "generation_done", "trajectories")):
            known = list(output.glob("config_g*.json"))
            if not known:
                raise SystemExit("Untracked generation outputs exist; use a new --output-dir.")
        (output / "splits").mkdir(exist_ok=True)
        split = output / "splits" / f"{dataset}.json"
        source_split = proxy / "splits" / f"{dataset}.json"
        if split.exists() and split.read_bytes() != source_split.read_bytes():
            raise SystemExit("Existing training split differs; use a new --output-dir.")
        if not split.exists():
            shutil.copy2(source_split, split)
        pool = output / "proxy_pool"
        if pool.exists() or pool.is_symlink():
            if pool.resolve() != (proxy / "proxy_pool").resolve():
                raise SystemExit("Existing proxy pool differs; use a new --output-dir.")
        else:
            pool.symlink_to(proxy / "proxy_pool", target_is_directory=True)
        OUT = output
        torch.set_num_threads(4)
        manifest.write_text(json.dumps(config, indent=2) + "\n")
        result = generate(dataset, "D_independent", args.seed, ipc=args.ipc)
        print("Generated:", result)


if __name__ == "__main__":
    main("cifar100")
