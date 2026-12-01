import argparse, json, time
from pathlib import Path
import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from models.resnet_cifar import make_resnet18
from training.data import build_loaders
from training.common import seed_everything,resolve_device,save_json,atomic_torch_save,evaluate

def run(cfg):
    seed=cfg['seed']; seed_everything(seed); device=resolve_device(cfg.get('device','cuda'))
    out=Path(cfg['output_dir'])/f'seed_{seed}'/'stage_a'; out.mkdir(parents=True,exist_ok=True)
    tr,va,te=build_loaders(cfg['data_root'],seed,cfg['batch_size'],cfg.get('num_workers',4),cfg.get('val_fraction',.1),Path(cfg['output_dir'])/f'seed_{seed}'/'splits')
    model=make_resnet18().to(device); criterion=nn.CrossEntropyLoss()
    opt=SGD(model.parameters(),lr=cfg['lr'],momentum=cfg.get('momentum',.9),weight_decay=cfg.get('weight_decay',5e-4),nesterov=True)
    sched=CosineAnnealingLR(opt,T_max=cfg['epochs'],eta_min=cfg.get('min_lr',1e-4)); start=0; best=0.; history=[]
    if cfg.get('resume'):
        ck=torch.load(cfg['resume'],map_location=device,weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); start=ck['epoch']+1; best=ck['best_val_acc']; history=ck.get('history',[])
    scaler=torch.amp.GradScaler('cuda',enabled=bool(cfg.get('amp',True) and device.type=='cuda'))
    for epoch in range(start,cfg['epochs']):
        tic=time.time(); model.train(); loss_sum=0.; correct=0; count=0
        for x,y in tr:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()): logits=model(x); loss=criterion(logits,y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); loss_sum+=float(loss)*y.numel(); correct+=int((logits.argmax(1)==y).sum()); count+=y.numel()
        model.eval(); vl=0.; vc=0; vn=0
        with torch.no_grad():
            for x,y in va:
                x=x.to(device); y=y.to(device); logits=model(x); vl+=float(criterion(logits,y))*y.numel(); vc+=int((logits.argmax(1)==y).sum()); vn+=y.numel()
        sched.step(); row={'epoch':epoch+1,'train_loss':loss_sum/count,'train_accuracy':correct/count,'val_loss':vl/vn,'val_accuracy':vc/vn,'lr':opt.param_groups[0]['lr'],'epoch_seconds':time.time()-tic}; history.append(row); print(row,flush=True)
        ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'epoch':epoch,'best_val_acc':max(best,row['val_accuracy']),'history':history,'config':cfg}
        atomic_torch_save(ck,out/'last.pt')
        if row['val_accuracy']>best:
            best=row['val_accuracy']; ck['best_val_acc']=best; atomic_torch_save(ck,out/'best.pt')
        save_json(out/'history.json',history)
    best_ck=torch.load(out/'best.pt',map_location=device,weights_only=False); model.load_state_dict(best_ck['model'])
    # Save encoder separately, excluding the classifier head.
    enc={k:v for k,v in model.state_dict().items() if not k.startswith('fc.')}; atomic_torch_save({'encoder_state':enc,'architecture':'cifar_resnet18','seed':seed},out/'encoder.pt')
    test=evaluate(model,te,device,criterion,releases=1,seed=seed)
    report={'stage':'A','seed':seed,'best_epoch':int(best_ck['epoch']+1),'best_validation_accuracy':best,'test_accuracy':test['mean_single_release_accuracy'],'test_cross_entropy':test['mean_test_cross_entropy'],'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'history':history}
    save_json(out/'summary.json',report); return report
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/stage_a.json'); p.add_argument('--set',nargs='*',default=[]); a=p.parse_args(); cfg=json.loads(Path(a.config).read_text())
    for item in a.set:
        k,v=item.split('=',1); cfg[k]=json.loads(v)
    run(cfg)
