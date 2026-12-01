import argparse,json,time,copy
from pathlib import Path
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from models.resnet_cifar import make_resnet18,encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.data import build_loaders
from training.common import seed_everything,resolve_device,save_json,atomic_torch_save,evaluate

class ProtectedModel(nn.Module):
    def __init__(self,encoder,adapter,operator,receiver): super().__init__(); self.encoder=encoder; self.adapter=adapter; self.operator=operator; self.receiver=receiver
    def forward(self,x,noise_generator=None):
        h=self.adapter(self.encoder(x))
        if getattr(self, 'adapter_bound', None) is not None:
            bound=float(self.adapter_bound)
            if not (0 < bound < float('inf')):
                raise ValueError('adapter_bound must be positive and finite')
            h=bound*torch.tanh(h/bound)
        z=self.operator(h,generator=noise_generator)
        return self.receiver(z)

def load_encoder(path,device):
    ck=torch.load(path,map_location=device,weights_only=False); classifier=make_resnet18(); enc=encoder_from_classifier(classifier)
    state=ck.get('encoder_state',ck.get('model',ck))
    # Accept either the encoder-only export or a full Stage A classifier checkpoint.
    state={k:v for k,v in state.items() if not k.startswith('fc.')}
    missing,unexpected=enc.load_state_dict(state,strict=False)
    if unexpected or any(not k.startswith('fc.') for k in missing): raise RuntimeError(f'Encoder checkpoint mismatch; missing={missing}, unexpected={unexpected}')
    return enc

def run(cfg):
    seed=cfg['seed']; seed_everything(seed); device=resolve_device(cfg.get('device','cuda')); stage=cfg['stage']
    out=Path(cfg['output_dir'])/f'seed_{seed}'/f'stage_{stage.lower()}'; out.mkdir(parents=True,exist_ok=True)
    tr,va,te=build_loaders(cfg['data_root'],seed,cfg['batch_size'],cfg.get('num_workers',4),cfg.get('val_fraction',.1),Path(cfg['output_dir'])/f'seed_{seed}'/'splits')
    enc=load_encoder(cfg['stage_a_checkpoint'],device); adapter=RepresentationAdapter().to(device); receiver=Receiver(hidden=cfg.get('receiver_hidden',512)).to(device); op=MLPOOperator(cfg.get('matrix_seed',71017)).to(device)
    if stage=='B2':
        torch.manual_seed(cfg.get('adapter_seed',82017)); adapter=RepresentationAdapter().to(device)
    init_path=Path(cfg['output_dir'])/f'seed_{seed}'/'stage_b1_initialization.pt'
    if stage=='B1':
        bundle={'adapter':copy.deepcopy(adapter.state_dict()),'receiver':copy.deepcopy(receiver.state_dict()),'matrix_seed':cfg.get('matrix_seed',71017),'seed':seed}
        atomic_torch_save(bundle,init_path)
    elif stage=='B2' and cfg.get('fixed_adapter_checkpoint'):
        b=torch.load(cfg['fixed_adapter_checkpoint'],map_location=device,weights_only=False); adapter.load_state_dict(b['adapter'])
    elif stage=='C':
        init=cfg.get('initialization_bundle')
        if init and Path(init).exists():
            b=torch.load(init,map_location=device,weights_only=False); adapter.load_state_dict(b['adapter']); receiver.load_state_dict(b['receiver'])
        else: raise FileNotFoundError('Stage C requires Stage B1 initialization bundle for matched initial adapter/receiver weights.')
    model=ProtectedModel(enc,adapter,op,receiver).to(device)
    model.adapter_bound=cfg.get('adapter_bound',None)
    for p in model.encoder.parameters(): p.requires_grad=(stage=='C')
    for p in model.adapter.parameters(): p.requires_grad=(stage!='B2')
    if stage in ('B1','B2'):
        model.encoder.eval()
        for m in model.encoder.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm): m.eval()
    groups=[]
    if stage=='C': groups=[{'params':model.encoder.parameters(),'lr':cfg.get('encoder_lr',cfg['lr'])},{'params':model.adapter.parameters(),'lr':cfg.get('adapter_lr',cfg['lr'])},{'params':model.receiver.parameters(),'lr':cfg.get('receiver_lr',cfg['lr'])}]
    else:
        groups=[{'params':model.receiver.parameters(),'lr':cfg.get('receiver_lr',cfg['lr'])}]
        if stage=='B1':
            groups.append({'params':model.adapter.parameters(),'lr':cfg.get('adapter_lr',cfg['lr'])})
    opt=AdamW(groups,weight_decay=cfg.get('weight_decay',5e-4)); sched=CosineAnnealingLR(opt,T_max=cfg['epochs']); criterion=nn.CrossEntropyLoss(); scaler=torch.amp.GradScaler('cuda',enabled=bool(cfg.get('amp',True) and device.type=='cuda'))
    best=0.; history=[]; start=0
    if cfg.get('resume'):
        ck=torch.load(cfg['resume'],map_location=device,weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); best=ck['best_val_acc']; history=ck.get('history',[]); start=ck['epoch']+1
    for epoch in range(start,cfg['epochs']):
        tic=time.time(); model.train()
        if stage in ('B1','B2'):
            model.encoder.eval()
            for m in model.encoder.modules():
                if isinstance(m,nn.modules.batchnorm._BatchNorm): m.eval()
        loss_sum=0.; correct=0; count=0; grad_norm=0.
        grad_norm_sum=0.; grad_norm_max=0.; grad_batches=0
        gradient_clip_norm=cfg.get('gradient_clip_norm', None)
        if gradient_clip_norm is not None:
            gradient_clip_norm=float(gradient_clip_norm)
            if not (0 < gradient_clip_norm < float('inf')):
                raise ValueError('gradient_clip_norm must be positive and finite')
        for x,y in tr:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()): logits=model(x); loss=criterion(logits,y)
            if not torch.isfinite(loss).all().item():
                raise FloatingPointError(f'Nonfinite loss: stage={stage}, epoch={epoch+1}, batch={grad_batches+1}')
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            for g in grads:
                if not torch.isfinite(g).all().item():
                    raise FloatingPointError(f'Nonfinite gradient: stage={stage}, epoch={epoch+1}, batch={grad_batches+1}')
            if grads:
                grad_norm=float(torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads])
                ).item())
                if not (grad_norm < float('inf')):
                    raise FloatingPointError(f'Nonfinite gradient norm: stage={stage}, epoch={epoch+1}, batch={grad_batches+1}')
                grad_norm_sum+=grad_norm
                grad_norm_max=max(grad_norm_max,grad_norm)
                grad_batches+=1
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.grad is not None],
                    max_norm=gradient_clip_norm,
                    error_if_nonfinite=True
                )
            scaler.step(opt); scaler.update()
            loss_sum+=loss.detach().item()*y.numel()
            correct+=int((logits.argmax(1)==y).sum())
            count+=y.numel()
        model.eval(); vl=0.; vc=0; vn=0
        with torch.no_grad():
            for x,y in va:
                x=x.to(device); y=y.to(device); logits=model(x); vl+=float(criterion(logits,y))*y.numel(); vc+=int((logits.argmax(1)==y).sum()); vn+=y.numel()
        sched.step(); row={'epoch':epoch+1,'train_loss':loss_sum/count,'train_accuracy':correct/count,'val_loss':vl/vn,'val_accuracy':vc/vn,'lr':[g['lr'] for g in opt.param_groups],'gradient_norm_last_batch':grad_norm,'gradient_norm_mean':grad_norm_sum/max(grad_batches,1),'gradient_norm_max':grad_norm_max,'gradient_clip_norm':gradient_clip_norm,'epoch_seconds':time.time()-tic}; history.append(row); print(row,flush=True)
        ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'epoch':epoch,'best_val_acc':max(best,row['val_accuracy']),'history':history,'config':cfg}
        atomic_torch_save(ck,out/'last.pt')
        if row['val_accuracy']>best: best=row['val_accuracy']; ck['best_val_acc']=best; atomic_torch_save(ck,out/'best.pt')
        save_json(out/'history.json',history)
    bestck=torch.load(out/'best.pt',map_location=device,weights_only=False); model.load_state_dict(bestck['model']); model.eval()
    res=evaluate(model,te,device,criterion,operator=op,releases=10,seed=seed+5000)
    preds=res.pop('modal_predictions'); res['majority_vote_accuracy']=float((preds.cpu()==torch.cat([y for _,y in te],dim=0)).float().mean())
    report={'stage':stage,'seed':seed,'best_epoch':int(bestck['epoch']+1),'best_validation_accuracy':best,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'test':res,'history':history,'initialization_audit':{'encoder':'Stage A best checkpoint','encoder_trainable':stage=='C','adapter_trainable':stage=='B1' or stage=='C','receiver_trainable':True,'adapter_initialization':'matched trainable initialization' if stage in ('B1','C') else 'fixed random or supplied checkpoint','matrix_seed':cfg.get('matrix_seed',71017)}}
    save_json(out/'summary.json',report); return report
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--set',nargs='*',default=[]); a=p.parse_args(); cfg=json.loads(Path(a.config).read_text())
    for item in a.set:
        k,v=item.split('=',1); cfg[k]=json.loads(v)
    run(cfg)
