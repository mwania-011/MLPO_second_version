"""CLI for frozen Phase 2C validation-only receiver-input Gaussian diagnostic."""
import argparse
import json
from pathlib import Path
from security_evaluation.phase2c_gaussian import calibrate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--split",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=20261027)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--noise-stds",type=float,nargs="+",default=[0,0.01,0.025,0.05,0.1,0.2])
    a=p.parse_args()
    result=calibrate(checkpoint=a.checkpoint,split_path=a.split,data_root=a.data_root,
        output=a.output,device=a.device,seed=a.seed,batch_size=a.batch_size,grid=a.noise_stds)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
