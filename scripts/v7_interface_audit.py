"""Read-only MLPO-v7 interface and data prerequisite audit."""
from pathlib import Path
import ast, hashlib, json, os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_mlpo_attack_v7'/'interface_audit'
TARGETS=[
 'security_evaluation/observation_export_r2.py',
 'security_evaluation/reconstruction_r3.py',
 'scripts/mlpo_attack_v6.py',
 'scripts/mlpo_attack_resistance_matched_v2.py',
 'scripts/run_mlpo_advanced_attack_one_touch.ps1',
 'mlpo_v5/keyed_release.py',
 'tests/test_attribute_inference_prerequisites.py',
 'configs/reconstruction_r3.json',
]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def functions(node):
 result=[]
 for n in ast.walk(node):
  if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
   args=[a.arg for a in n.args.posonlyargs+n.args.args+n.args.kwonlyargs]
   result.append({'name':n.name,'line':n.lineno,'args':args})
 return result

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 report={'files':[],'datasets':[],'checkpoint_candidates':[],'status':'INSPECTION_ONLY'}
 for rel in TARGETS:
  p=ROOT/rel
  item={'path':rel,'exists':p.is_file()}
  if p.is_file():
   item['sha256']=digest(p)
   if p.suffix=='.py':
    try:item['functions']=functions(ast.parse(p.read_text(encoding='utf-8-sig')))
    except Exception as e:item['parse_error']=str(e)
   # Source snapshots are provided for interface review; not executed.
   (OUT/(rel.replace('/','__')+'.txt')).write_text(p.read_text(encoding='utf-8-sig',errors='replace'),encoding='utf-8')
  report['files'].append(item)
 for base in [ROOT/'data',ROOT.parent/'MLPO-v4-GitHub'/'data']:
  for dataset in ['celeba','cifar-10-batches-py']:
   p=base/dataset
   if p.exists():
    attrs=[]
    if dataset=='celeba':
     attrs=[str(q.relative_to(p)) for q in p.rglob('*') if q.is_file() and ('attr' in q.name.lower() or 'partition' in q.name.lower())][:30]
    report['datasets'].append({'path':str(p),'attribute_or_partition_files':attrs})
 for base in [ROOT/'artifacts',ROOT/'results_r2_observations',ROOT.parent/'MLPO-v4-GitHub'/'results']:
  if base.exists():
   report['checkpoint_candidates'] += [{'path':str(p),'size':p.stat().st_size} for p in base.rglob('*.pt') if p.is_file()][:40]
 (OUT/'interface_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print('PASS: Read-only interface audit completed')
 print('Report:',OUT/'interface_report.json')
 print('Missing source files:',[x['path'] for x in report['files'] if not x['exists']])
 print('Datasets:',len(report['datasets']))
 print('NOTE: No attacks have been executed by this audit.')
if __name__=='__main__':main()
