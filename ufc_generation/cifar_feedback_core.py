"""Student-feedback CIFAR study, with development-only gates before test access.

Pilot: A step / B no resized crop / C B+gradient feedback / D C+independent residual.
All keep original base-loss checkpoint selection to isolate the update change.
GM uses real CE and synthetic four-teacher dynamic KL/mixup, unit-normalized
gradients of the last residual conv and classifier, and frozen-BN proxy states.
Existing teachers / initialization pool may have seen development examples;
development is a screening set, not a claim of independent generalization.
"""
import os
os.environ['WANDB_MODE']='disabled'
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import sys,json,time,random,hashlib,subprocess,csv,math,traceback,argparse,fcntl,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision as tv
from torchvision import transforms as tr
import cifar_feedback_support as U

ROOT=U.ROOT;OUT=ROOT/'student_feedback_20260909';U.OUT=OUT
ARMS=['A_step','B_no_crop','C_gradient','D_independent']
GSEEDS=[9701,9702,9703];SSEEDS=[9801,9802,9803]
T=1000;GM_EVERY=5;GM_START=100;GM_RATIO=.25

def write(p,obj):U.write_json(p,obj)

def status(**fields):
    write(OUT/'STATUS.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),**fields))

def split_data(ds):
    file=OUT/'splits'/f'{ds}.json'
    if file.exists():return json.loads(file.read_text())
    c=U.config(ds)[0]
    data=getattr(tv.datasets,'CIFAR10' if c==10 else 'CIFAR100')(str(ROOT/'data'),train=True,download=False)
    labels=np.asarray(data.targets);rng=np.random.default_rng(9690);train=[];dev=[]
    for y in range(c):
        ids=np.flatnonzero(labels==y);rng.shuffle(ids)
        dev.extend(ids[:5000//c].tolist());train.extend(ids[5000//c:].tolist())
    assert len(dev)==5000 and len(train)==45000 and not set(dev)&set(train)
    result={'train':sorted(train),'dev':sorted(dev),'split_seed':9690,'official_test_accessed':False}
    write(file,result);return result

def train_bank(ds):
    c,mean,std,_,_=U.config(ds)
    data=getattr(tv.datasets,'CIFAR10' if c==10 else 'CIFAR100')(str(ROOT/'data'),train=True,download=False)
    ids=split_data(ds)['train'];x=torch.from_numpy(np.asarray(data.data)[ids].copy()).permute(0,3,1,2).float()/255
    x=(x-torch.tensor(mean)[None,:,None,None])/torch.tensor(std)[None,:,None,None]
    y=torch.tensor(np.asarray(data.targets)[ids]);by_class=[torch.where(y==k)[0].numpy() for k in range(c)]
    return x,y,by_class

def student(ds):
    m=tv.models.resnet18(num_classes=U.config(ds)[0]);m.conv1=nn.Conv2d(3,64,3,1,1,bias=False);m.maxpool=nn.Identity()
    return m.cuda()

def prepare_pool(ds,epochs=5):
    folder=OUT/'proxy_pool'/ds;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():return
    U.seed_all(9680);m=student(ds)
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
        xx=U.render(x,ds)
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
    c,_,_,_,short=U.config(ds);base=torch.load(ROOT/'init_images'/short/f'tensor_{k}.pt',map_location='cuda').detach()
    independent=arm=='D_independent';use_gm=arm in ('C_gradient','D_independent')
    U.seed_all(gseed+idx*10000+k)
    aug_rng=random.Random(gseed+idx*10000+k);gm_rng=np.random.default_rng(gseed+idx*10000+k+661)
    delta=torch.zeros_like(base if independent else base[:1],requires_grad=True)
    opt=torch.optim.Adam([delta],lr=.25,betas=(.5,.9),eps=1e-8)
    y=torch.arange(c,device='cuda');best=float('inf');best_t=-1;best_x=U.render(base.clone(),ds)
    trace=[];weight=None;gm_calls=0;start=time.time()
    for t in range(n):
        opt.param_groups[0]['lr']=.125*(1+math.cos(math.pi*t/n));opt.zero_grad(set_to_none=True)
        x=base+delta
        if arm=='A_step':scale=1. if t/n<.65 else .08
        else:scale=1.
        view=U.draw(x,scale,aug_rng)
        logits=teachers[idx](U.apply_view(x,view))
        base_loss=F.cross_entropy(logits,y)+U.bn(hooks[idx])+sum(U.mpfc_losses(x,base))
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
            best=float(base_loss.detach());best_t=t;best_x=U.render(x.detach().clone(),ds)
        if t%50==0 or t==n-1:
            trace.append({'step':t,'base_loss':float(base_loss.detach()),'gm_loss':float(extra.detach()),
               'gm_weight':weight,'best_t':best_t,'delta_norm':float(delta.detach().norm()),**details})
        for m in teachers:m.audit_feature=None
    assert torch.isfinite(best_x).all() and best_x.shape==base.shape
    record={'dataset':ds,'arm':arm,'generation_seed':gseed,'teacher':idx,'init':k,'steps':n,
       'seconds':time.time()-start,'best_t':best_t,'base_best_loss':best,'gm_calls':gm_calls,'gm_weight':weight,
       'selection':'minimum unchanged base objective across stochastic views','trace':trace,
       'pixel_parameter_count':delta.numel(),'expanded_image_count':c,
       'final_projection_gap':float(((base+delta).detach()-U.render((base+delta).detach(),ds)).norm())}
    return best_x,record

def generate(ds,arm,gseed,ipc=10):
    target=OUT/'synthetic'/ds/f'g{gseed}'/arm
    marker=OUT/'generation_done'/ds/f'g{gseed}'/f'{arm}.json'
    if marker.exists():return target
    c,_,_,_,short=U.config(ds);ninit=int(ipc/(4/c+1));total=5*ninit
    use_gm=arm in ('C_gradient','D_independent')
    teachers=[];hooks=[]
    for idx in range(4):
        m,h=U.load_teacher(ds,idx);teachers.append(m);hooks.append(h)
    pool=load_pool(ds) if use_gm else []
    bank=train_bank(ds) if use_gm else None
    for k in range(ninit):U.save_batch(target,torch.load(ROOT/'init_images'/short/f'tensor_{k}.pt',map_location='cpu'),ds,k)
    for idx in range(4):
        for k in range(ninit):
            path=OUT/'trajectories'/ds/f'g{gseed}'/arm/f'teacher{idx}_init{k}.json';ipc_id=(idx+1)*ninit+k
            if path.exists() and all((target/f'new{y:03d}'/f'class{y:03d}_id{ipc_id:03d}.jpg').exists() for y in range(c)):continue
            x,record=optimize(ds,arm,gseed,idx,k,teachers,hooks,pool,bank)
            U.save_batch(target,x,ds,ipc_id);write(path,record)
            print('GENERATED',ds,arm,gseed,idx,k,'seconds',round(record['seconds'],1),'gm_calls',record['gm_calls'],flush=True)
    assert [len(list((target/f'new{y:03d}').glob('*.jpg'))) for y in range(c)]==[total]*c
    write(marker,{'arm':arm,'seed':gseed,'ipc_nominal':ipc,'expanded_images_per_class':total,'dataset':ds,
       'budget_note':'D has independent residuals; comparable exported image count, not equivalent UFC compressed parameter budget'})
    for m,hs in zip(teachers,hooks):
        for h in hs:h.close()
        m.audit_handle.remove();m.audit_feature=None
    del teachers,hooks,pool,bank;torch.cuda.empty_cache()
    return target
