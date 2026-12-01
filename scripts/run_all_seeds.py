"""Sequential multi-seed runner. Stage A must complete before B1/B2/C."""
import argparse,json,subprocess,sys
from pathlib import Path
SEEDS=[20261017,20261018,20261019]
def run(cmd): subprocess.run(cmd,check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda'); p.add_argument('--data-root',default='./data'); p.add_argument('--output-dir',default='./results'); p.add_argument('--a-epochs',type=int,default=200); p.add_argument('--bc-epochs',type=int,default=100); a=p.parse_args()
    for seed in SEEDS:
        common=[f'seed={seed}',f'data_root={json.dumps(a.data_root)}',f'output_dir={json.dumps(a.output_dir)}',f'device={json.dumps(a.device)}']
        run([sys.executable,'-m','training.train_stage_a','--config','configs/stage_a.json','--set',*common,f'epochs={a.a_epochs}'])
        ck=f'{a.output_dir}/seed_{seed}/stage_a/best.pt'; init=f'{a.output_dir}/seed_{seed}/stage_b1_initialization.pt'
        for stage in ('B1','B2'):
            run([sys.executable,'-m','training.train_stage_b','--config',f'configs/stage_{stage.lower()}.json','--set',*common,f'epochs={a.bc_epochs}',f'stage_a_checkpoint={json.dumps(ck)}'])
        run([sys.executable,'-m','training.train_stage_c','--config','configs/stage_c.json','--set',*common,f'epochs={a.bc_epochs}',f'stage_a_checkpoint={json.dumps(ck)}',f'initialization_bundle={json.dumps(init)}'])
