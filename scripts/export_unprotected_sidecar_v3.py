"""Export genuine pre-adapter 64D Stage-C encoder features aligned with frozen release bundle IDs."""
import argparse, hashlib, json
from pathlib import Path
import torch
from security_evaluation.observation_export_r2 import _load_frozen_models, _normalize

EXPECTED_A='581f5730ace3e1f8a97d23f19eba38ec9796ebaba4c642783a73b852f882ea47'
EXPECTED_C='8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74'

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--source',required=True);p.add_argument('--stage-a',required=True);p.add_argument('--stage-c',required=True);p.add_argument('--output',required=True);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--device',default='cuda')
 a=p.parse_args();src=Path(a.source);out=Path(a.output)
 if out.exists():
  print('EXISTS: sidecar already present; not overwriting:',out);return
 if digest(a.stage_a)!=EXPECTED_A or digest(a.stage_c)!=EXPECTED_C:raise RuntimeError('Frozen checkpoint fingerprint mismatch')
 b=torch.load(src,map_location='cpu',weights_only=True)
 if b.get('schema')!='mlpo-v5-real-multirelease-v1':raise ValueError('Unexpected bundle schema')
 if b['checkpoint_sha256']!={'stage_a':EXPECTED_A,'stage_c':EXPECTED_C}:raise ValueError('Bundle checkpoint mismatch')
 device=torch.device(a.device)
 _,model,loaded=_load_frozen_models(Path(a.stage_a),Path(a.stage_c),device)
 model.eval();result={}
 for split in ('train','val'):
  c=b['channels'][split];ids=c['ids'];raw=c['images']
  if len(ids)!=len(raw) or len(set(ids))!=len(ids):raise ValueError('Invalid or duplicate IDs')
  features=[]
  with torch.inference_mode():
   for start in range(0,len(ids),a.batch_size):
    x=raw[start:start+a.batch_size].float()
    if x.max()>1.01:x=x/255.
    if x.min()<0 or x.max()>1.01:raise ValueError('Expected raw RGB [0,1] or uint8')
    f=model.encoder(_normalize(x).to(device)).cpu().float()
    if f.ndim!=2 or f.shape[1]!=64:raise ValueError(f'Unexpected encoder features {f.shape}')
    features.append(f)
  result[split]={'ids':list(ids),'features':torch.cat(features)}
  print(split,len(ids),tuple(result[split]['features'].shape),flush=True)
 payload={'schema':'mlpo-unprotected-sidecar-v3','source_sha256':digest(src),'checkpoint_sha256':b['checkpoint_sha256'],'channel_semantics':'Stage-C frozen encoder(x), before adapter, quantization, projection, and mask','channels':result,'official_test_accessed':False}
 out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('xb') as f:torch.save(payload,f)
 print(json.dumps({'sidecar':str(out),'sha256':digest(out),'source_sha256':payload['source_sha256']},indent=2))
if __name__=='__main__':main()
