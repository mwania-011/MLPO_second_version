"""Read-only MLPO-v7 repository and artifact inventory. Python 3.10+."""
import argparse, ast, hashlib, json, os, platform, subprocess, sys
from pathlib import Path

KEYWORDS = ('attack','inver','reconstruct','observation','release','celeba','attribute','gan','unet','checkpoint','privacy','receiver','export','baseline','v6')
EXCLUDE = {'.git','.venv','venv','__pycache__','node_modules','.pytest_cache','data','datasets'}
SUFFIXES = {'.py','.json','.yaml','.yml','.ps1','.md'}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def run(*args):
    try:
        p=subprocess.run(args,text=True,capture_output=True,timeout=15)
        return {'exit':p.returncode,'stdout':p.stdout.strip()[:5000],'stderr':p.stderr.strip()[:1500]}
    except Exception as e:return {'error':str(e)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--out',type=Path,default=Path('results_mlpo_attack_v7/preflight'))
    ap.add_argument('--max-files',type=int,default=6000)
    a=ap.parse_args(); root=a.root.resolve(); out=a.out.resolve()
    if not (root/'.git').exists():raise SystemExit('FAIL: Not a Git working tree: '+str(root))
    if root==out or root in out.parents and out.name=='.git':raise SystemExit('Unsafe output path')
    out.mkdir(parents=True,exist_ok=True)
    git={'branch':run('git','-C',str(root),'branch','--show-current'),
         'head':run('git','-C',str(root),'rev-parse','HEAD'),
         'status':run('git','-C',str(root),'status','--short')}
    if git['branch'].get('stdout')=='main':
        print('WARNING: Current branch is main; this audit is read-only, but do not implement changes on main.')
    entries=[]; candidate=[]; skipped=0
    for base,dirs,files in os.walk(root):
        dirs[:]=[d for d in dirs if d not in EXCLUDE and not d.startswith('results_') and not d.startswith('smoke_')]
        for name in files:
            p=Path(base)/name
            if p.suffix.lower() not in SUFFIXES:continue
            if len(entries)>=a.max_files:skipped+=1;continue
            rel=p.relative_to(root).as_posix()
            if rel.startswith('results_mlpo_attack_v7/'):continue
            try:
                size=p.stat().st_size
                if size>2_000_000:continue
                item={'path':rel,'size':size,'sha256':digest(p)}
                if p.suffix=='.py':
                    try:
                        tree=ast.parse(p.read_text(encoding='utf-8-sig'))
                        item['symbols']=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))][:50]
                    except (SyntaxError,UnicodeError) as e:item['parse_error']=str(e)
                entries.append(item)
                if any(k in rel.lower() for k in KEYWORDS):candidate.append(item)
            except (OSError,PermissionError) as e:entries.append({'path':rel,'error':str(e)})
    artifacts=[]
    for p in root.iterdir():
        if p.is_dir() and (p.name.startswith('results') or 'celeba' in p.name.lower()):
            artifacts.append({'path':p.name,'type':'directory'})
        elif p.is_file() and p.suffix.lower() in ('.pt','.pth','.ckpt'):
            artifacts.append({'path':p.name,'type':'checkpoint','size':p.stat().st_size,'sha256':digest(p)})
    deps={}
    for mod in ('torch','torchvision','numpy','sklearn','skimage','PIL'):
        try:
            import importlib.metadata as im
            dist={'sklearn':'scikit-learn','skimage':'scikit-image','PIL':'Pillow'}.get(mod,mod)
            deps[mod]=im.version(dist)
        except Exception as e:deps[mod]='unavailable: '+str(e)
    try:
        import torch
        deps['cuda_available']=torch.cuda.is_available()
        deps['cuda_device']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:deps['torch_probe_error']=str(e)
    report={'protocol':'MLPO-v7 preflight v1','read_only':True,'root':str(root),'python':sys.version,'platform':platform.platform(),
            'git':git,'dependencies':deps,'files_scanned':len(entries),'files_skipped_limit':skipped,
            'candidate_source_files':candidate,'top_level_artifacts':artifacts,
            'not_verified':['frozen checkpoint identity','exact observation tensor schema','dataset split integrity','CelebA labels','attacker evaluation','receiver equivalence']}
    (out/'inventory.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'all_source_hashes.json').write_text(json.dumps(entries,indent=2),encoding='utf-8')
    with (out/'candidate_paths.txt').open('w',encoding='utf-8') as f:
        for x in candidate:f.write(x['path']+'\n')
    print('PASS: Read-only inventory generated')
    print('Git branch:',git['branch'].get('stdout'))
    print('Git HEAD:',git['head'].get('stdout'))
    print('Candidate files:',len(candidate),'of',len(entries))
    print('CUDA:',deps.get('cuda_available'),deps.get('cuda_device'))
    print('Output:',out)
    print('NEXT: Share inventory.json and candidate_paths.txt to wire attacks to the actual MLPO interfaces.')

if __name__=='__main__':main()
