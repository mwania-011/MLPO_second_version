"""Matched five-method CIFAR-10/SVHN classification campaign.

Train each method independently on the same seeded train/validation split.
Select on validation only; evaluate official test once after selection.
No reconstruction/overhead claims are made by this script.
"""
from __future__ import annotations
import argparse, copy, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.verified_recovery.verified_core import loaders, sha256, ClassificationModel
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo, forward_with_observation
from scripts.verified_recovery.staged_initialization import initialize_staged_model

METHODS = ("unprotected", "gaussian_perturbation", "quantization_only",
           "learned_feature_obfuscation", "mlpo")
SEEDS = (20261017, 20261018, 20261019)

class LearnedObfuscation(nn.Module):
    """Explicit trainable 512->64 bottleneck; not claimed to reproduce a published baseline."""
    def __init__(self):
        super().__init__()
        import torchvision
        self.encoder = torchvision.models.resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.obfuscator = nn.Sequential(nn.Linear(512,256), nn.ReLU(),
                                         nn.Linear(256,64), nn.Tanh())
        self.classifier = nn.Sequential(nn.Linear(64,512), nn.ReLU(), nn.Linear(512,10))
    def forward(self, x):
        z = self.obfuscator(self.encoder(x))
        return self.classifier(z), z

class MatchedModel(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        if method == "mlpo":
            self.net = build_authentic_mlpo(matrix_seed=71017, temperature=2.0)
        elif method == "learned_feature_obfuscation":
            self.net = LearnedObfuscation()
        else:
            self.net = ClassificationModel("resnet18", "unprotected")
    def forward(self, x, generator=None):
        if self.method == "mlpo":
            return forward_with_observation(self.net, x, noise_generator=generator)
        if self.method == "learned_feature_obfuscation":
            return self.net(x)
        features = self.net.encoder(x)
        if self.method == "gaussian_perturbation":
            if generator is None:
                noise = torch.randn_like(features)
            else:
                noise = torch.randn(features.shape, device=features.device,
                                    dtype=features.dtype, generator=generator)
            features = features + 0.1 * noise
        elif self.method == "quantization_only":
            # STE during training, exact quantization during evaluation.
            quant = torch.round(features * 4) / 4
            features = features + (quant - features).detach() if self.training else quant
        return self.net.classifier(features), features

def evaluate(model, loader, device, noise_seed):
    model.eval()
    gen = torch.Generator(device=device.type).manual_seed(noise_seed)
    correct = total = 0
    loss_sum = 0.
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits, _ = model(x, generator=gen)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    if total != len(loader.dataset):
        raise RuntimeError("Incomplete evaluation")
    return {"accuracy_pct": 100 * correct / total, "cross_entropy": loss_sum / total,
            "evaluated_images": total}

def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("cifar10","svhn"))
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", default="results_matched_table_i_classification_v1")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--artifact-root", default=None,
                   help="Required for verified historical Stage A/B1 MLPO initialization (CIFAR-10 only)")
    p.add_argument("--init-checkpoint", default=None,
                   help="Optional explicit compatible pretrained model state_dict; strict load")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        p.error("epochs, batch size and learning rate must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the matched GPU campaign")
    device = torch.device(f"cuda:{args.gpu}")
    root = Path(args.output_root) / args.dataset / args.method / f"seed_{args.seed}"
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output {root}")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    train, val, test, metadata = loaders(args.dataset, args.data_root, args.seed,
                                          args.batch_size, workers=args.workers, download=False)
    if args.artifact_root and args.init_checkpoint:
        p.error("--artifact-root and --init-checkpoint are mutually exclusive")
    if args.artifact_root and (args.method != "mlpo" or args.dataset != "cifar10"):
        p.error("--artifact-root is supported only for CIFAR-10 MLPO")
    if args.method == "mlpo" and args.artifact_root:
        from scripts.train_pretrained_mlpo import EXPECTED
        if args.seed not in EXPECTED:
            raise RuntimeError(f"No verified Stage A/B1 expected hashes for seed {args.seed}")
        staged_model, initialization = initialize_staged_model(
            args.artifact_root, args.seed, *EXPECTED[args.seed])
        model = MatchedModel(args.method)
        model.net = staged_model
        model = model.to(device)
    else:
        model = MatchedModel(args.method).to(device)
        initialization = "random"
    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError("Expected checkpoint with state_dict")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        initialization = {"path": args.init_checkpoint, "sha256": sha256(args.init_checkpoint)}
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    root.mkdir(parents=True, exist_ok=False)
    save_json(root / "config.json", {"args": vars(args), "split": metadata,
              "initialization": initialization, "method_definition": (
                  "trainable_512_to_64_tanh_bottleneck" if args.method=="learned_feature_obfuscation"
                  else "original_mlpo_operator_and_receiver" if args.method=="mlpo"
                  else args.method), "official_test_accessed": False})
    best_acc = -1.; best_epoch = None; history = []
    for epoch in range(1, args.epochs+1):
        started = time.perf_counter()
        model.train()
        train_loss = 0.; train_count = 0
        for x,y in train:
            x,y = x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits,_ = model(x)
            loss = F.cross_entropy(logits,y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            train_loss += loss.item()*len(y); train_count += len(y)
        validation = evaluate(model,val,device,args.seed+100000)
        record = {"epoch":epoch,"train_loss":train_loss/train_count,
                  "validation":validation,"elapsed_seconds":time.perf_counter()-started}
        history.append(record)
        if validation["accuracy_pct"] > best_acc:
            best_acc = validation["accuracy_pct"]; best_epoch=epoch
            tmp = root / "best.pt.tmp"
            torch.save({"state_dict":model.state_dict(),"seed":args.seed,
                "dataset":args.dataset,"method":args.method,"epoch":epoch,
                "split_index_sha256":metadata["split_index_sha256"],
                "validation":validation,"initialization":initialization},tmp)
            os.replace(tmp,root/"best.pt")
        scheduler.step()
        save_json(root/"history.json",history)
        print(json.dumps(record),flush=True)
    selected = torch.load(root/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(selected["state_dict"],strict=True)
    test_result = evaluate(model,test,device,args.seed+200000)
    report = {"status":"MEASURED_CLASSIFICATION_ONLY",
        "dataset":args.dataset,"method":args.method,"seed":args.seed,
        "epochs_completed":args.epochs,"best_epoch":best_epoch,
        "best_validation_accuracy_pct":best_acc,"official_test":test_result,
        "checkpoint_sha256":sha256(root/"best.pt"),
        "split_index_sha256":metadata["split_index_sha256"],
        "reconstruction_metrics":None,"overhead_metrics":None,
        "warning":"Learned obfuscation is an explicit experimental baseline; not a reproduction of a published method."}
    save_json(root/"classification.json",report)
    print(json.dumps({"report":str(root/"classification.json"),**report},indent=2),flush=True)

if __name__=="__main__":
    main()
