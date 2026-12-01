import argparse, hashlib, json
from pathlib import Path
import torch

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def describe(v):
    if isinstance(v,torch.Tensor): return {'shape':list(v.shape),'dtype':str(v.dtype)}
    if isinstance(v,dict): return {'type':'dict','keys':list(map(str,v.keys()))[:50]}
    return {'type':type(v).__name__,'preview':str(v)[:160]}

def main():
    a=argparse.ArgumentParser();a.add_argument('--checkpoint',required=True);a.add_argument('--expected-sha256',required=True);a.add_argument('--output',required=True);args=a.parse_args()
    p=Path(args.checkpoint).resolve();o=Path(args.output)
    if o.exists():raise FileExistsError('Refusing to overwrite '+str(o))
    actual=sha256(p)
    if actual.lower()!=args.expected_sha256.lower():raise RuntimeError(f'CHECKPOINT HASH MISMATCH: {actual}')
    ck=torch.load(p,map_location='cpu',weights_only=False)
    if not isinstance(ck,dict):raise RuntimeError('Checkpoint is not a dictionary')
    data={'checkpoint':str(p),'sha256':actual,'top_level':{str(k):describe(v) for k,v in ck.items()}}
    for k,v in ck.items():
        if isinstance(v,dict) and v and all(isinstance(t,torch.Tensor) for t in v.values()):
            data.setdefault('state_dict_candidates',{})[str(k)]={str(name):describe(t) for name,t in list(v.items())[:100]}
    o.parent.mkdir(parents=True,exist_ok=True);o.write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2)[:20000]);print('PASS: frozen checkpoint fingerprint matched; inspection only; no GPU experiment executed')
if __name__=='__main__':main()
