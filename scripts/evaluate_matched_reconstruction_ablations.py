"""Read-only official-test reconstruction scoring for matched six-variant attacks."""
import argparse,csv,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
import run_matched_reconstruction_ablations as audit
import run_resnet_ablation as base
import run_full_mlpo_recovery as full
from training.data import MEAN,STD

def main():
    p=argparse.ArgumentParser()
    for k in ("run","checkpoint","data-root","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--feature-batch-size",type=int,default=256)
    args=p.parse_args()
    run=Path(args.run).resolve();ckpt=Path(args.checkpoint).resolve();out=Path(args.output).resolve()
    if out.exists():raise FileExistsError(f"Refusing overwrite: {out}")
    if base.sha(ckpt)!=base.EXPECTED_SHA:raise RuntimeError("Frozen checkpoint SHA mismatch")
    protocol=json.loads((run/"protocol.json").read_text())
    result=json.loads((run/"results.json").read_text())
    if result["status"]!="VALIDATION_SELECTION_COMPLETE":raise RuntimeError("Attack training incomplete")
    if protocol["source_checkpoint_sha256"]!=base.EXPECTED_SHA:raise RuntimeError("Provenance mismatch")
    seeds=protocol["args"]["seeds"]
    expected={(v,a,s) for v in audit.VARIANTS for a in audit.ATTACKERS for s in seeds}
    rows=result["rows"]
    if len(rows)!=len(expected) or {(r["variant"],r["architecture"],r["seed"]) for r in rows}!=expected:
        raise RuntimeError("Missing or duplicate attacker selection")
    if args.device.startswith("cuda") and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    device=torch.device(args.device)
    model,_=full.load_model(ckpt,device)
    ds=datasets.CIFAR10(str(Path(args.data_root).resolve()),train=False,download=False,
      transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)]))
    if len(ds)!=10000:raise RuntimeError("Expected 10000 official CIFAR-10 test images")
    loader=DataLoader(ds,batch_size=args.feature_batch_size,shuffle=False,num_workers=0)
    out.mkdir(parents=True)
    measured=[]
    for variant in audit.VARIANTS:
        x,y=audit.extract(model,loader,variant,protocol["args"]["noise_seed"]+200006,device)
        for arch in audit.ATTACKERS:
            for seed in seeds:
                path=run/variant/arch/f"seed_{seed}"/"best_attacker.pt"
                obj=torch.load(path,map_location="cpu",weights_only=False)
                if (obj["architecture"]!=arch or obj["seed"]!=seed or
                    obj["source_checkpoint_sha256"]!=base.EXPECTED_SHA):
                    raise RuntimeError(f"Attacker provenance mismatch: {path}")
                net=audit.ARCH[arch](x.shape[1]).to(device)
                net.load_state_dict(obj["attacker"],strict=True)
                score=audit.score(net,x,y,args.batch_size,device)
                row={"variant":variant,"attacker":arch,"seed":seed,
                     "best_epoch":obj["best_epoch"],**score}
                measured.append(row)
                (out/"results.json").write_text(json.dumps({"status":"IN_PROGRESS","rows":measured},indent=2))
                print(f"{variant} {arch} {seed} MSE={score['mse']:.7f} PSNR={score['psnr_db']:.4f}",flush=True)
                del net
        del x,y
        if device.type=="cuda":torch.cuda.empty_cache()
    if base.sha(ckpt)!=base.EXPECTED_SHA:raise RuntimeError("Frozen checkpoint changed")
    (out/"results.json").write_text(json.dumps({"status":"TEST_COMPLETE","rows":measured,
       "scope":"V4-style operator observation reconstruction, RGB [0,1] targets",
       "psnr":"mean of per-image PSNR with MAX=1"},indent=2))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(measured[0]));w.writeheader();w.writerows(measured)
    print(f"TEST_COMPLETE: {out}",flush=True)
if __name__=="__main__":main()
