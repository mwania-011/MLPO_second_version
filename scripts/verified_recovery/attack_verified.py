"""Real feature-to-image MLP attack on a verified classification run.
Threat model: attacker observes model.observe(image) and has auxiliary train pairs.
This is ONE attack architecture, not a comprehensive MLPO security assessment.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from verified_core import ClassificationModel, loaders, seed_everything, write_json, sha256

class Decoder(nn.Module):
    def __init__(self,feature_dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(feature_dim,2048),nn.ReLU(),
                               nn.Linear(2048,3072),nn.Sigmoid())
    def forward(self,z): return self.net(z).reshape(-1,3,32,32)

def denormalize(x,mean,std):
    m=x.new_tensor(mean)[None,:,None,None]
    s=x.new_tensor(std)[None,:,None,None]
    return (x*s+m).clamp(0,1)

def eval_attack(encoder,decoder,loader,device,mean,std,calculate_ssim=False):
    encoder.eval(); decoder.eval(); sum_sq=0.; n_pixels=0; n_images=0; ssim_sum=0.
    if calculate_ssim:
        from skimage.metrics import structural_similarity
    with torch.inference_mode():
        for x,_ in loader:
            x=x.to(device)
            target=denormalize(x,mean,std)
            _,z=encoder(x)
            rec=decoder(z)
            err=(rec-target).square()
            sum_sq+=err.sum().item(); n_pixels+=err.numel(); n_images+=x.size(0)
            if calculate_ssim:
                gt=target.permute(0,2,3,1).cpu().numpy()
                pred=rec.permute(0,2,3,1).cpu().numpy()
                for i in range(x.size(0)):
                    ssim_sum+=float(structural_similarity(gt[i],pred[i],channel_axis=-1,data_range=1.0))
    mse=sum_sq/n_pixels
    result={'mse':mse,'psnr_db':-10*math.log10(mse) if mse>0 else None,
            'ssim':ssim_sum/n_images if calculate_ssim else None,
            'evaluated_images':n_images,'pixel_range':[0,1]}
    if n_images!=len(loader.dataset): raise RuntimeError('Incomplete attacker evaluation')
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--classification-dir',required=True)
    p.add_argument('--data-root',required=True)
    p.add_argument('--attacker-seed',type=int,required=True)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    source=Path(a.classification_dir)
    report=json.loads((source/'classification.json').read_text(encoding='utf8'))
    if report['status']!='CLASSIFICATION_MEASURED_NOT_PRIVACY_VERIFIED':
        raise RuntimeError('Invalid source classification status')
    if sha256(source/'best.pt')!=report['checkpoint_sha256']:
        raise RuntimeError('Classifier checkpoint hash mismatch')
    dataset=report['dataset']; method=report['method']; arch=report['architecture']
    seed=report['seed']; seed_everything(a.attacker_seed)
    device=torch.device('cuda',a.gpu)
    train,val,test,metadata=loaders(dataset,a.data_root,seed,a.batch_size,a.workers)
    if metadata['split_index_sha256']!=torch.load(source/'best.pt',map_location='cpu',weights_only=True)['split_index_sha256']:
        raise RuntimeError('Dataset split mismatch')
    model=ClassificationModel(arch,method).to(device)
    ckpt=torch.load(source/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ckpt['state_dict']); model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    decoder=Decoder(model.dim).to(device)
    opt=torch.optim.Adam(decoder.parameters(),lr=a.lr)
    out=source/'attacks'/('SMOKE_ONLY' if a.smoke else 'feature_mlp')/f'attacker_seed_{a.attacker_seed}'
    if out.exists(): raise FileExistsError(f'Attack output exists: {out}')
    out.mkdir(parents=True)
    mean,std=metadata['normalization']
    best=float('inf'); history=[]
    try:
        for epoch in range(1,a.epochs+1):
            decoder.train(); processed=0; batches=0; loss_sum=0.
            for x,_ in train:
                x=x.to(device)
                target=denormalize(x,mean,std)
                with torch.no_grad(): _,observations=model(x)
                rec=decoder(observations.detach())
                loss=(rec-target).square().mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                processed+=x.size(0); batches+=1; loss_sum+=loss.item()*x.size(0)
                if a.smoke and batches>=2: break
            if not a.smoke and processed!=len(train.dataset):
                raise RuntimeError('Incomplete attacker epoch')
            validation=eval_attack(model,decoder,val,device,mean,std)
            history.append({'epoch':epoch,'train_mse':loss_sum/processed,
                            'processed_images':processed,'validation':validation})
            write_json(out/'history.json',history)
            if validation['mse']<best:
                best=validation['mse']
                torch.save({'state_dict':decoder.state_dict(),'feature_dim':model.dim,
                            'attacker_seed':a.attacker_seed},out/'best_decoder.pt')
            print(json.dumps(history[-1]),flush=True)
            if a.smoke: break
        if a.smoke:
            write_json(out/'status.json',{'status':'SMOKE_ONLY_NOT_FOR_PUBLICATION'}); return
        decoder.load_state_dict(torch.load(out/'best_decoder.pt',map_location='cpu',weights_only=True)['state_dict'])
        result=eval_attack(model,decoder,test,device,mean,std,calculate_ssim=True)
        write_json(out/'attack.json',{'status':'MEASURED_SINGLE_MLP_ATTACK',
            'threat_model':'attacker observes classifier feature vector and trains with auxiliary image-feature pairs',
            'dataset':dataset,'method':method,'architecture':arch,'classifier_seed':seed,
            'attacker_seed':a.attacker_seed,'classifier_checkpoint_sha256':report['checkpoint_sha256'],
            'attacker_checkpoint_sha256':sha256(out/'best_decoder.pt'),
            'best_validation_mse':best,'official_test':result,
            'limitation':'Only one MLP attack; not an MLPO keyed-release attack or proof of privacy'})
        print('MEASURED ATTACK:',out/'attack.json')
    except BaseException as exc:
        write_json(out/'failure.json',{'error':repr(exc),'epochs_completed':len(history)})
        raise

if __name__=='__main__': main()
