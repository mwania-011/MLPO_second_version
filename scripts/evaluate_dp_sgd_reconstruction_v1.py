"""DP-SGD-specific matched reconstruction evaluation for frozen MLPO-v5 checkpoints.

Attacks the raw 64-D adapter output of six frozen Opacus checkpoints.
No DP training, checkpoint modification, or test-based attacker selection occurs.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts.dp_sgd_integrated_v1 import make_model
from scripts.run_matched_reconstruction_attacks_v1 import MLPDecoder, ConvDecoder
from scripts.verified_recovery.verified_core import make_datasets


EPSILONS = (2, 4, 8)
DATASETS = ("cifar10", "svhn")
ATTACKER_SEEDS = (20261018, 20261019, 20261020)
DECODERS = ("mlp", "conv")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_rgb(x, mean, std):
    mean = torch.as_tensor(mean, device=x.device).view(1, 3, 1, 1)
    std = torch.as_tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def windowed_ssim(x, y):
    if x.shape != y.shape or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
        raise ValueError("SSIM requires matched NCHW RGB 32x32 images")
    coords = torch.arange(11, device=x.device, dtype=torch.float64) - 5
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = torch.outer(g, g).to(dtype=x.dtype).reshape(1, 1, 11, 11).repeat(3, 1, 1, 1)
    def filt(t):
        return F.conv2d(t, kernel, groups=3)
    mx, my = filt(x), filt(y)
    vx = (filt(x*x) - mx*mx).clamp_min(0)
    vy = (filt(y*y) - my*my).clamp_min(0)
    cov = filt(x*y) - mx*my
    c1, c2 = .01**2, .03**2
    result = ((2*mx*my+c1)*(2*cov+c2)) / ((mx*mx+my*my+c1)*(vx+vy+c2))
    return result.flatten(1).mean(1)


def metrics(decoder, features, images, batch_size, device):
    decoder.eval()
    totals = {"mse": 0.0, "psnr_db": 0.0, "ssim_windowed": 0.0}
    count = 0
    with torch.inference_mode():
        for i in range(0, len(features), batch_size):
            z = features[i:i+batch_size].to(device)
            target = images[i:i+batch_size].to(device)
            pred = decoder(z)
            mse = (pred-target).square().flatten(1).mean(1)
            psnr = -10 * torch.log10(mse.clamp_min(1e-12))
            ssim = windowed_ssim(pred, target)
            for key, vals in (("mse", mse), ("psnr_db", psnr), ("ssim_windowed", ssim)):
                totals[key] += float(vals.double().sum().item())
            count += len(z)
    if count != len(features):
        raise RuntimeError("Incomplete reconstruction evaluation")
    return {"images": count, **{k: v/count for k, v in totals.items()}}


def extract(model, dataset, mean, std, batch_size, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    zs, imgs = [], []
    model.eval()
    with torch.inference_mode():
        for x, _ in loader:
            x = x.to(device)
            _, z = model(x)
            if z.ndim != 2 or z.shape[1] != 64:
                raise RuntimeError(f"Expected raw 64-D adapter output, got {tuple(z.shape)}")
            zs.append(z.detach().cpu().contiguous())
            imgs.append(to_rgb(x, mean, std).cpu().contiguous())
    return torch.cat(zs), torch.cat(imgs)


def train_decoder(name, train_z, train_y, val_z, val_y, seed, epochs, batch_size, lr, device, out):
    seed_all(seed)
    decoder = (MLPDecoder() if name == "mlp" else ConvDecoder()).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=1e-4)
    best = float("inf")
    best_epoch = None
    for epoch in range(1, epochs+1):
        decoder.train()
        gen = torch.Generator().manual_seed(seed * 1000003 + epoch)
        order = torch.randperm(len(train_z), generator=gen)
        for ids in order.split(batch_size):
            z, y = train_z[ids].to(device), train_y[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(decoder(z), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite attacker loss")
            loss.backward()
            optimizer.step()
        val = metrics(decoder, val_z, val_y, batch_size, device)
        print(json.dumps({"stage":"attacker_validation","epoch":epoch,"seed":seed,
                          "decoder":name,"validation":val}), flush=True)
        if val["mse"] < best:
            best, best_epoch = val["mse"], epoch
            torch.save({"state_dict":decoder.state_dict(),"epoch":epoch,"validation":val},
                       out / "selected_decoder.pt")
    selected = torch.load(out / "selected_decoder.pt", map_location="cpu", weights_only=True)
    decoder.load_state_dict(selected["state_dict"], strict=True)
    return decoder, selected["epoch"], selected["validation"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint-root", default="results_dp_sgd_integrated_v1")
    p.add_argument("--output-root", default="results_dp_sgd_reconstruction_v1")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--deterministic", action="store_true")
    a = p.parse_args()
    if a.seed != 20261017 or a.epochs < 1 or a.batch_size < 1 or a.lr <= 0:
        p.error("Invalid frozen classifier seed or attacker settings")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    if a.deterministic:
        if a.device.startswith("cuda") and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            p.error("Set CUBLAS_WORKSPACE_CONFIG before Python startup")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False

    output = Path(a.output_root)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing campaign: {output}")
    device = torch.device(a.device)
    output.mkdir(parents=True, exist_ok=False)
    all_rows = []

    from torchvision import transforms as T
    from torchvision.datasets import CIFAR10, SVHN

    for dataset_name in DATASETS:
        train_aug, val_set, test_set, meta = make_datasets(
            dataset_name, a.data_root, a.seed, download=False)
        mean, std = meta["normalization"]
        transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        if dataset_name == "cifar10":
            clean_full = CIFAR10(root=a.data_root, train=True, download=False, transform=transform)
        else:
            clean_full = SVHN(root=a.data_root, split="train", download=False, transform=transform)
        clean_train = Subset(clean_full, train_aug.indices)
        if len(clean_train) != meta["train_count"] or len(val_set) != meta["validation_count"]:
            raise RuntimeError("Dataset split count mismatch")

        for epsilon in EPSILONS:
            run = Path(a.checkpoint_root) / dataset_name / f"eps_{epsilon}" / f"seed_{a.seed}"
            cp = run / "final.pt"
            protocol_path = run / "frozen_protocol.json"
            completion_path = run / "training_complete.json"
            class_path = run / "official_test_classification.json"
            for f in (cp, protocol_path, completion_path, class_path):
                if not f.is_file():
                    raise FileNotFoundError(f"Missing required DP-SGD artifact: {f}")
            before = {str(f):sha256(f) for f in (cp, protocol_path, completion_path, class_path)}
            completed = json.loads(completion_path.read_text(encoding="utf-8"))
            classification = json.loads(class_path.read_text(encoding="utf-8"))
            payload = torch.load(cp, map_location="cpu", weights_only=True)
            if payload.get("method") != "dp_sgd_candidate_groupnorm":
                raise RuntimeError("Unexpected DP-SGD checkpoint method")
            if payload.get("dataset") != dataset_name or payload.get("seed") != a.seed:
                raise RuntimeError("DP-SGD checkpoint identity mismatch")
            if payload.get("protocol", {}).get("target_epsilon") != epsilon:
                raise RuntimeError("DP-SGD target epsilon mismatch")
            if payload.get("split_index_sha256") != meta["split_index_sha256"]:
                raise RuntimeError("Dataset split fingerprint mismatch")
            if completed.get("checkpoint_sha256") != before[str(cp)]:
                raise RuntimeError("DP-SGD checkpoint hash differs from completion record")
            if classification.get("checkpoint_sha256") != before[str(cp)]:
                raise RuntimeError("Classification result checkpoint hash mismatch")
            if classification.get("status") != "OFFICIAL_TEST_CLASSIFICATION_COMPLETE":
                raise RuntimeError("Official classification evaluation is not complete")

            model = make_model().to(device)
            model.load_state_dict(payload["state_dict"], strict=True)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            train_z, train_y = extract(model, clean_train, mean, std, a.batch_size, device)
            val_z, val_y = extract(model, val_set, mean, std, a.batch_size, device)
            test_z, test_y = extract(model, test_set, mean, std, a.batch_size, device)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for decoder_name in DECODERS:
                for attacker_seed in ATTACKER_SEEDS:
                    dest = output / dataset_name / f"eps_{epsilon}" / decoder_name / f"attacker_seed_{attacker_seed}"
                    dest.mkdir(parents=True, exist_ok=False)
                    decoder, selected_epoch, val_metrics = train_decoder(
                        decoder_name, train_z, train_y, val_z, val_y,
                        attacker_seed, a.epochs, a.batch_size, a.lr, device, dest)
                    test_metrics = metrics(decoder, test_z, test_y, a.batch_size, device)
                    row = {
                        "status":"DP_SGD_RECONSTRUCTION_COMPLETE",
                        "method":"DP-SGD",
                        "method_status":"TRAINING_RECORD_DP_CANDIDATE_NOT_INFERENCE_FEATURE_DP",
                        "dataset":dataset_name,"target_epsilon":epsilon,
                        "achieved_epsilon":payload["achieved_epsilon"],"delta":payload["delta"],
                        "classifier_seed":a.seed,"classifier_accuracy_pct":classification["accuracy_pct"],
                        "classifier_checkpoint_sha256":before[str(cp)],
                        "split_index_sha256":meta["split_index_sha256"],
                        "attacker_seed":attacker_seed,"decoder":decoder_name,
                        "attacker_selected_epoch":selected_epoch,
                        "attacker_train_images":len(train_z),"attacker_validation_images":len(val_z),
                        "attacker_test_images":len(test_z),
                        "validation":val_metrics,"official_test":test_metrics,
                        "observation":"Raw 64-D adapter output before receiver; no keyed release",
                        "metric_domain":"RGB [0,1]; per-image MSE and PSNR; 11x11 Gaussian windowed SSIM, sigma=1.5",
                        "privacy_scope":"DP-SGD protects training records under the stated sampling/accounting assumptions; this reconstruction experiment measures inference-time feature leakage and is not an inference-time DP guarantee."
                    }
                    with (dest/"metrics.json").open("x",encoding="utf-8") as f:
                        json.dump(row,f,indent=2,allow_nan=False); f.write("\n")
                    all_rows.append(row)
                    print(json.dumps({"stage":"official_test_reconstruction",**{
                        k:row[k] for k in ("dataset","target_epsilon","decoder","attacker_seed","official_test")
                    }}),flush=True)
                    del decoder
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            after = {str(f):sha256(f) for f in (cp, protocol_path, completion_path, class_path)}
            if before != after:
                raise RuntimeError("A frozen DP-SGD source artifact changed during attack evaluation")
            del train_z, train_y, val_z, val_y, test_z, test_y

    summaries = []
    for dataset_name in DATASETS:
        for epsilon in EPSILONS:
            for decoder_name in DECODERS:
                group = [r for r in all_rows if r["dataset"]==dataset_name
                         and r["target_epsilon"]==epsilon and r["decoder"]==decoder_name]
                if len(group) != len(ATTACKER_SEEDS):
                    raise RuntimeError("Incomplete attacker-seed group")
                summaries.append({
                    "method":"DP-SGD","dataset":dataset_name,"target_epsilon":epsilon,
                    "decoder":decoder_name,"attacker_seeds":list(ATTACKER_SEEDS),
                    "classifier_accuracy_pct":group[0]["classifier_accuracy_pct"],
                    **{metric:{
                        "mean":float(np.mean([r["official_test"][metric] for r in group])),
                        "std_sample":float(np.std([r["official_test"][metric] for r in group],ddof=1))
                    } for metric in ("mse","psnr_db","ssim_windowed")}
                })
    report = {
        "status":"ALL_SIX_DP_SGD_CHECKPOINTS_RECONSTRUCTED",
        "datasets":list(DATASETS),"target_epsilons":list(EPSILONS),
        "attacker_seeds":list(ATTACKER_SEEDS),"decoders":list(DECODERS),
        "total_attacker_runs":len(all_rows),
        "results":all_rows,"summary":summaries,
        "limitations":[
            "DP-SGD is a training-record privacy baseline, not an inference-time representation privacy mechanism.",
            "This evaluation exposes the raw 64-D adapter output before the receiver.",
            "Results are candidate empirical evidence, not a formal guarantee against all reconstruction attacks.",
            "The three attacker seeds and two decoder families define the evaluated attacker budget."
        ]
    }
    with (output/"dp_sgd_reconstruction_summary.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False); f.write("\n")
    print(json.dumps({"status":report["status"],"total_attacker_runs":len(all_rows),
                      "summary_path":str((output/"dp_sgd_reconstruction_summary.json").resolve())}),flush=True)


if __name__ == "__main__":
    main()
