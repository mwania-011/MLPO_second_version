"""Read-only inventory of local MLPO checkpoints and evaluation artifacts.
Does not execute inference, load pickle checkpoints, or change any source files.
"""
import argparse, hashlib, json, os, pathlib, re

CHECKPOINT_SUFFIXES={'.pt','.pth','.ckpt','.safetensors'}
METRIC_SUFFIXES={'.json','.csv'}
DATASETS=('cifar10','cifar-10','cifar_10','svhn')
METRIC_TERMS=('accuracy','acc_pct','test_acc','test_accuracy','validation_accuracy','best_acc','official_test','evaluated_images','checkpoint_sha256','split_index_sha256','dataset','method','seed','epoch','status')

def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
 return h.hexdigest()

def extract(obj, prefix='', depth=0):
 if depth>5: return {}
 out={}
 if isinstance(obj,dict):
  for k,v in obj.items():
   name=f'{prefix}.{k}' if prefix else str(k)
   if isinstance(v,(dict,list)):
    out.update(extract(v,name,depth+1))
   elif any(term in str(k).lower() for term in METRIC_TERMS) and isinstance(v,(str,int,float,bool,type(None))):
    out[name]=v
 elif isinstance(obj,list):
  if len(obj)<=10:
   for i,v in enumerate(obj): out.update(extract(v,f'{prefix}[{i}]',depth+1))
 return out

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--root',action='append',required=True,help='Project root to scan; repeatable')
 p.add_argument('--output',default='mlpo_checkpoint_audit.json')
 p.add_argument('--max-json-mb',type=int,default=10)
 args=p.parse_args()
 report={'type':'read_only_inventory_not_inference_verification','roots':[], 'checkpoints':[], 'metric_artifacts':[], 'errors':[], 'notes':['Accuracy is not verified by filename or JSON alone. Reproduce inference on the official test set using the recorded model, split, and preprocessing.','Checkpoint hashes are SHA-256 of bytes; checkpoints are never unpickled by this script.']}
 for raw in args.root:
  root=pathlib.Path(raw).expanduser().resolve()
  report['roots'].append({'path':str(root),'exists':root.exists()})
  if not root.exists(): continue
  for dirpath,dirnames,filenames in os.walk(root):
   dirnames[:]=[d for d in dirnames if d not in {'.git','.venv','venv','node_modules','__pycache__','data','datasets'}]
   for name in filenames:
    path=pathlib.Path(dirpath)/name
    low=str(path).lower()
    if path.suffix.lower() in CHECKPOINT_SUFFIXES:
     if not any(tag in low for tag in DATASETS) and not any(t in low for t in ('stage_a','stage_c','best.pt')): continue
     try:
      st=path.stat()
      record={'path':str(path),'bytes':st.st_size,'sha256':sha256(path)}
      report['checkpoints'].append(record)
      print('CHECKPOINT',record['path'],record['sha256'],flush=True)
     except Exception as exc: report['errors'].append({'path':str(path),'error':str(exc)})
    elif path.suffix.lower() in METRIC_SUFFIXES and any(t in low for t in ('result','evaluat','metric','report','history','summary','config','validation','svhn','cifar10')):
     try:
      if path.stat().st_size>args.max_json_mb*1024*1024: continue
      if path.suffix.lower()=='.json':
       data=json.loads(path.read_text(encoding='utf-8-sig'))
       metrics=extract(data)
       if metrics:
        report['metric_artifacts'].append({'path':str(path),'fields':metrics})
        print('METRICS',str(path),json.dumps(metrics,ensure_ascii=False)[:400],flush=True)
     except Exception as exc: report['errors'].append({'path':str(path),'error':str(exc)})
 out=pathlib.Path(args.output).resolve()
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
 print('AUDIT_REPORT',out)
 print('COUNTS',json.dumps({'checkpoints':len(report['checkpoints']),'metric_artifacts':len(report['metric_artifacts']),'errors':len(report['errors'])}))
if __name__=='__main__': main()
