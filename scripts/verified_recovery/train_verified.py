"""Train independent, accurately named reference/fixed-transform experiments."""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from verified_core import ClassificationModel, loaders, seed_everything, evaluate, write_json, sha256, git_sha

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['cifar10','svhn'],required=True)
    p.add_argument('--method',choices=['unprotected','gaussian','quantization','fixed_tanh'],required=True)
    p.add_argument('--architecture',choices=['resnet18','efficientnet_b0'],required=True)
    p.add_argument('--data-root',required=True)
    p.add_argument('--output-root',default='results_verified_v2')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--download',action='store_true')
    p.add_argument('--smoke',action='store_true',help='Isolated 2-batch smoke; never published')
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1: p.error('epochs and batch size must be positive')
    seed_everything(a.seed)
    if not torch.cuda.is_available(): raise RuntimeError('GPU required for this campaign')
    device=torch.device('cuda',a.gpu)
    output=Path(a.output_root)/('SMOKE_ONLY' if a.smoke else 'classification')/a.dataset/a.architecture/a.method/f'seed_{a.seed}'
    if output.exists(): raise FileExistsError(f'Output exists; refusing overwrite: {output}')
    output.mkdir(parents=True)
    train,val,test,metadata=loaders(a.dataset,a.data_root,a.seed,a.batch_size,a.workers,a.download)
    write_json(output/'dataset.json',metadata)
    model=ClassificationModel(a.architecture,a.method).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr)
    best=float('-inf'); history=[]
    try:
        for epoch in range(1,a.epochs+1):
            model.train(); processed=0; steps=0; total_loss=0.
            start=time.perf_counter()
            for x,y in train:
                x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits,_=model(x)
                loss=torch.nn.functional.cross_entropy(logits,y)
                loss.backward(); optimizer.step()
                processed+=y.numel(); steps+=1; total_loss+=loss.item()*y.numel()
                if a.smoke and steps>=2: break
            if not a.smoke and processed!=len(train.dataset):
                raise RuntimeError(f'INCOMPLETE EPOCH: {processed}/{len(train.dataset)}')
            torch.cuda.synchronize(device)
            validation=evaluate(model,val,device)
            row={'epoch':epoch,'processed_images':processed,'batches':steps,
                 'train_loss':total_loss/processed,'validation':validation,
                 'epoch_seconds':time.perf_counter()-start}
            history.append(row); write_json(output/'history.json',history)
            if validation['accuracy_pct']>best:
                best=validation['accuracy_pct']
                torch.save({'state_dict':model.state_dict(),'architecture':a.architecture,
                            'method':a.method,'dataset':a.dataset,'seed':a.seed,'epoch':epoch,
                            'split_index_sha256':metadata['split_index_sha256']},output/'best.pt')
            print(json.dumps(row),flush=True)
            if a.smoke: break
        if a.smoke:
            write_json(output/'status.json',{'status':'SMOKE_ONLY_NOT_FOR_PUBLICATION'})
            print('SMOKE ONLY; official test deliberately not evaluated'); return
        # Official test accessed only after checkpoint selection.
        checkpoint=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        test_metrics=evaluate(model,test,device)
        report={'status':'CLASSIFICATION_MEASURED_NOT_PRIVACY_VERIFIED',
                'dataset':a.dataset,'architecture':a.architecture,'method':a.method,
                'seed':a.seed,'epochs_completed':len(history),
                'train_samples_per_epoch':len(train.dataset),'validation_best_accuracy_pct':best,
                'official_test':test_metrics,'checkpoint':'best.pt',
                'checkpoint_sha256':sha256(output/'best.pt'),'git_commit':git_sha(),
                'torch_version':torch.__version__,'cuda_device':torch.cuda.get_device_name(device),
                'privacy_metrics':None,'overhead_metrics':None,
                'warning':'fixed_tanh is not a learned obfuscation baseline; MLPO not evaluated here'}
        write_json(output/'classification.json',report)
        print('CLASSIFICATION ONLY:',output/'classification.json')
    except BaseException as exc:
        write_json(output/'failure.json',{'error':repr(exc),'completed_epochs':len(history)})
        raise

if __name__=='__main__': main()
