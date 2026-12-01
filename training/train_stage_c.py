"""Stage C entry point; shares the carefully audited implementation with Stage B."""
from training.train_stage_b import run
import argparse,json
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/stage_c.json'); p.add_argument('--set',nargs='*',default=[]); a=p.parse_args(); cfg=json.loads(Path(a.config).read_text())
    for item in a.set:
        k,v=item.split('=',1); cfg[k]=json.loads(v)
    cfg['stage']='C'; run(cfg)
