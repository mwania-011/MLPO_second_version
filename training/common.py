import json, random, time
from pathlib import Path
import numpy as np
import torch

def seed_everything(seed, deterministic=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def resolve_device(name):
    if name.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA was requested but is unavailable; refusing silent CPU fallback.')
    return torch.device(name)

def save_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,default=str))

def evaluate(model,loader,device,criterion, operator=None, releases=1, seed=0):
    model.eval(); all_release_preds=[]; release_acc=[]; release_losses=[]; n=0
    with torch.no_grad():
        for r in range(releases):
            correct=0; total=0; loss_sum=0.0; preds=[]
            gen=torch.Generator(device='cpu').manual_seed(seed+r*100003)
            for x,y in loader:
                x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
                out=model(x, noise_generator=gen) if operator is not None else model(x)
                loss=criterion(out,y); p=out.argmax(1)
                correct+=int((p==y).sum()); total+=y.numel(); loss_sum+=float(loss)*y.numel(); preds.append(p.cpu())
            release_acc.append(correct/total); release_losses.append(loss_sum/total); all_release_preds.append(torch.cat(preds))
    pred=torch.stack(all_release_preds) # releases x examples
    modal= torch.mode(pred,dim=0).values
    return {'mean_single_release_accuracy':float(np.mean(release_acc)), 'std_release_accuracy':float(np.std(release_acc,ddof=1)) if releases>1 else 0.0,
            'release_accuracies':release_acc,'mean_test_cross_entropy':float(np.mean(release_losses)),
            'majority_vote_accuracy':None, 'prediction_disagreement':float((pred != modal.unsqueeze(0)).float().mean()), 'modal_predictions':modal}

def atomic_torch_save(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); tmp.replace(path)
