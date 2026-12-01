"""MLPO Stage-C-style recovery v1: isolated, validation-only training.

Run from repository root: python -m scripts.run_matched_five_methods_v2 ...
Does not evaluate official test data. Does not modify existing v1 artifacts.
Epoch-boundary deterministic resume requires same PyTorch/CUDA stack, workers=0,
unchanged data and model code, and deterministic supported CUDA operations.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.verified_recovery.verified_core import loaders, sha256, ClassificationModel
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo, forward_with_observation
from scripts.verified_recovery.staged_initialization import initialize_staged_model

METHODS = ("unprotected", "gaussian_perturbation", "quantization_only", "learned_feature_obfuscation", "mlpo")
SEEDS = (20261017, 20261018, 20261019)


class LearnedObfuscation(nn.Module):
    """Experimental trainable bottleneck, not a reproduced published method."""
    def __init__(self):
        super().__init__()
        import torchvision
        self.encoder = torchvision.models.resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.obfuscator = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 64), nn.Tanh())
        self.classifier = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Linear(512, 10))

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
                noise = torch.randn(features.shape, device=features.device, dtype=features.dtype, generator=generator)
            features = features + 0.1 * noise
        elif self.method == "quantization_only":
            quant = torch.round(features * 4.0) / 4.0
            features = features + (quant - features).detach() if self.training else quant
        return self.net.classifier(features), features


def atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def rng_snapshot():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def evaluate(model, loader, device, noise_seed):
    model.eval()
    gen = torch.Generator(device=device.type).manual_seed(noise_seed)
    correct = total = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits, _ = model(x, generator=gen)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    if total != len(loader.dataset):
        raise RuntimeError("Incomplete validation evaluation")
    return {"accuracy_pct": 100.0 * correct / total, "cross_entropy": loss_sum / total, "evaluated_images": total}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("cifar10", "svhn", "cifar100"))
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", default="results_cifar100_stagea_recovery_v1")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01, help="Legacy argument retained for config compatibility")
    p.add_argument("--encoder-lr", type=float, default=0.0001)
    p.add_argument("--adapter-lr", type=float, default=0.001)
    p.add_argument("--receiver-lr", type=float, default=0.001)
    p.add_argument("--freeze-epochs", type=int, default=3)
    p.add_argument("--gradient-clip-norm", type=float, default=5.0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--artifact-root", default=None, help="Verified Stage A/B1 initialization; CIFAR-10 MLPO only")
    p.add_argument("--stage-a-encoder", default=None, help="Verified Stage A encoder checkpoint")
    p.add_argument("--init-checkpoint", default=None, help="Compatible strict-load state_dict checkpoint")
    p.add_argument("--resume", action="store_true", help="Resume an existing v2 run from latest.pt")
    p.add_argument("--max-epochs-this-invocation", type=int, default=None, help="Stop cleanly after this many additional epochs; useful for resume testing")
    p.add_argument("--deterministic", action="store_true", help="Enable PyTorch deterministic algorithms (may reject unsupported operations)")
    a = p.parse_args(argv)
    if a.epochs < 1 or a.batch_size < 1 or a.lr <= 0 or a.workers != 0 or a.freeze_epochs < 0 or any(v <= 0 for v in (a.encoder_lr, a.adapter_lr, a.receiver_lr, a.gradient_clip_norm)):
        p.error("epochs, batch-size, lr must be positive and workers must equal 0")
    if a.max_epochs_this_invocation is not None and a.max_epochs_this_invocation < 1:
        p.error("max-epochs-this-invocation must be positive")
    if a.artifact_root and a.init_checkpoint:
        p.error("artifact-root and init-checkpoint are mutually exclusive")
    if a.artifact_root and (a.dataset != "cifar10" or a.method != "mlpo"):
        p.error("artifact-root is supported only for CIFAR-10 MLPO")
    if a.method != "mlpo":
        p.error("Recovery experiment is restricted to authentic MLPO")
    if a.dataset == "cifar10" and not a.artifact_root:
        p.error("Verified Stage A/B1 artifact-root is mandatory for CIFAR-10")
    if a.dataset == "svhn" and not a.init_checkpoint:
        p.error("SVHN recovery requires an explicit initialization checkpoint")
    if a.dataset == "cifar100":
        if not a.stage_a_encoder:
            p.error("CIFAR-100 requires --stage-a-encoder")
        if a.artifact_root or a.init_checkpoint:
            p.error("CIFAR-100 uses Stage A encoder transfer only")
    elif a.stage_a_encoder:
        p.error("--stage-a-encoder is restricted to CIFAR-100")
    return a



def same_json(left, right):
    """Compare JSON-compatible data without tuple/list serialization differences."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )

def main(argv=None):
    a = arguments(argv)
    if a.dataset != "cifar100" or a.method != "mlpo":
        raise ValueError("CIFAR-100 MLPO only")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing silent CPU fallback")
    if a.deterministic:
        # Must be set before CUDA BLAS handles are initialized.
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(f"cuda:{a.gpu}")
    root = Path(a.output_root) / a.dataset / a.method / f"seed_{a.seed}"
    latest_path = root / "latest.pt"
    if a.resume:
        if not latest_path.is_file() or not (root / "config.json").is_file():
            raise FileNotFoundError("Resume requires existing latest.pt and config.json")
    elif root.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {root}")

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    # Dataset constructor may create a test dataset object; the test loader is NEVER iterated.
    train, val, _unused_test, metadata = loaders(a.dataset, a.data_root, a.seed, a.batch_size, workers=0, download=False)
    config_args = {k: v for k, v in vars(a).items() if k not in ("resume", "max_epochs_this_invocation")}
    # Require explicit initialization for authentic pretrained MLPO; random MLPO must be explicitly chosen by omitting it.
    if a.artifact_root:
        from scripts.train_pretrained_mlpo import EXPECTED
        if a.seed not in EXPECTED:
            raise RuntimeError(f"No verified Stage A/B1 hashes for seed {a.seed}")
        staged, initialization = initialize_staged_model(a.artifact_root, a.seed, *EXPECTED[a.seed])
        model = MatchedModel(a.method)
        model.net = staged
    else:
        model = MatchedModel(a.method)
        if a.dataset == "cifar100":
            from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo
            model.net = build_authentic_mlpo(
                matrix_seed=71017,
                temperature=2.0,
                num_classes=100,
            )
        initialization = {"type": "random"}
    if a.init_checkpoint:
        ckpt = torch.load(a.init_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError("Expected checkpoint dictionary with state_dict")
        model.net.load_state_dict(ckpt["state_dict"], strict=True)
        initialization = {"type": "strict_checkpoint", "path": a.init_checkpoint, "sha256": sha256(a.init_checkpoint)}
    if a.dataset == "cifar100":
        from scripts.verified_recovery.staged_initialization import ALLOWED_ENCODER_EXCLUSIONS

        stage_a_path = Path(a.stage_a_encoder)

        if not stage_a_path.is_file():
            raise FileNotFoundError(stage_a_path)

        stage_a_hash = sha256(stage_a_path)
        expected_hash = "581f5730ace3e1f8a97d23f19eba38ec9796ebaba4c642783a73b852f882ea47"

        if stage_a_hash != expected_hash:
            raise RuntimeError("Stage A SHA256 mismatch")

        checkpoint = torch.load(
            stage_a_path, map_location="cpu", weights_only=True
        )
        encoder_state = checkpoint["model"]

        excluded = set(encoder_state) - set(model.net.encoder.state_dict())

        if excluded != ALLOWED_ENCODER_EXCLUSIONS:
            raise RuntimeError(f"Unexpected encoder exclusions: {excluded}")

        filtered = {
            k: v for k, v in encoder_state.items()
            if k not in excluded
        }

        model.net.encoder.load_state_dict(filtered, strict=True)

        for key, value in filtered.items():
            if not torch.equal(model.net.encoder.state_dict()[key], value):
                raise RuntimeError(f"Encoder mismatch: {key}")

        initialization = {
            "type": "stage_a_encoder_transfer",
            "stage_a_path": str(stage_a_path),
            "stage_a_sha256": stage_a_hash,
            "encoder_tensors_verified": len(filtered),
            "adapter": "seeded_random_initialization",
            "receiver": "seeded_random_initialization",
            "num_classes": 100,
        }

    model = model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.net.encoder.parameters(), "lr": a.encoder_lr, "name": "encoder"},
        {"params": model.net.adapter.parameters(), "lr": a.adapter_lr, "name": "adapter"},
        {"params": model.net.receiver.parameters(), "lr": a.receiver_lr, "name": "receiver"},
    ], weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)

    if a.resume:
        saved_config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if not same_json(saved_config["args"], config_args) or not same_json(saved_config["split"], metadata):
            raise RuntimeError("Resume config/split mismatch; refusing to continue")
        if saved_config["initialization"] != initialization:
            raise RuntimeError("Resume initialization mismatch")
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if not same_json(state["args"], config_args) or not same_json(state["split"], metadata):
            raise RuntimeError("Latest checkpoint config/split mismatch")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"])
        start_epoch = int(state["epoch"]) + 1
        best_acc = float(state["best_acc"])
        best_epoch = state["best_epoch"]
        history = state["history"]
        if len(history) != start_epoch - 1:
            raise RuntimeError("Checkpoint history length mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(root / "config.json", {
            "args": config_args, "split": metadata, "initialization": initialization,
            "official_test_evaluated": False,
            "protocol": "stagec_style_recovery_v1_separate_optimization_budget",
            "public_release_privacy_metrics": None,
            "method_definition": ("trainable_512_to_64_tanh_bottleneck" if a.method == "learned_feature_obfuscation"
                                  else "authentic_mlpo_operator_receiver" if a.method == "mlpo" else a.method),
            "note": "Separate AdamW staged optimization experiment; NOT the original matched-SGD baseline. No causal accuracy gains implied.",
        })
        start_epoch = 1
        best_acc = -1.0
        best_epoch = None
        history = []

    end_epoch = a.epochs if a.max_epochs_this_invocation is None else min(a.epochs, start_epoch + a.max_epochs_this_invocation - 1)
    for epoch in range(start_epoch, end_epoch + 1):
        started = time.perf_counter()
        model.train()
        freeze_encoder = epoch <= a.freeze_epochs
        for p in model.net.encoder.parameters():
            p.requires_grad_(not freeze_encoder)
        if freeze_encoder:
            model.net.encoder.eval()
        else:
            for module in model.net.encoder.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        train_loss = 0.0
        train_count = 0
        grad_sum = {name: 0.0 for name in ("encoder", "adapter", "receiver")}
        grad_batches = 0
        clipped_batches = 0
        for x, y in train:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss epoch {epoch}")
            loss.backward()
            for name in grad_sum:
                params = getattr(model.net, name).parameters()
                squared = sum(float(p.grad.detach().float().square().sum().item())
                              for p in params if p.grad is not None)
                grad_sum[name] += squared ** 0.5
            total_norm = nn.utils.clip_grad_norm_(model.parameters(), a.gradient_clip_norm, error_if_nonfinite=True)
            clipped_batches += int(float(total_norm) > a.gradient_clip_norm)
            grad_batches += 1
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_count += len(y)
        if train_count != len(train.dataset):
            raise RuntimeError("Incomplete training epoch")
        validation = evaluate(model, val, device, a.seed + 100000)
        record = {"epoch": epoch, "train_loss": train_loss / train_count,
                   "validation": validation, "elapsed_seconds": time.perf_counter() - started,
                   "encoder_frozen": freeze_encoder,
                   "module_grad_norm_mean": {k: v / max(1, grad_batches) for k, v in grad_sum.items()},
                   "gradient_clipped_fraction": clipped_batches / max(1, grad_batches),
                   "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}}
        history.append(record)
        if validation["accuracy_pct"] > best_acc:
            best_acc = validation["accuracy_pct"]
            best_epoch = epoch
            atomic_torch(root / "best.pt", {
                "state_dict": model.state_dict(), "epoch": epoch, "seed": a.seed,
                "dataset": a.dataset, "method": a.method, "validation": validation,
                "split_index_sha256": metadata["split_index_sha256"], "initialization": initialization,
            })
        scheduler.step()
        # latest.pt is the authoritative commit point; history is recoverable from it.
        atomic_torch(latest_path, {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "rng": rng_snapshot(),
            "history": history, "best_acc": best_acc, "best_epoch": best_epoch,
            "args": config_args, "split": metadata,
        })
        atomic_json(root / "history.json", history)
        print(json.dumps(record), flush=True)

    finished = end_epoch == a.epochs
    report = {
        "source_sha256": "b9539b5580c89bf1284e7e4c37dcf10d9b5eb57cec8e9f4d03fd4bdab02fe94a",
        "status": "VALIDATION_COMPLETE" if finished else "PAUSED_RESUMABLE",
        "dataset": a.dataset, "method": a.method, "seed": a.seed,
        "epochs_completed": end_epoch, "epochs_target": a.epochs,
        "best_epoch": best_epoch, "best_validation_accuracy_pct": best_acc,
        "official_test_evaluated": False, "official_test": None,
        "checkpoint_sha256": sha256(root / "best.pt") if (root / "best.pt").exists() else None,
        "split_index_sha256": metadata["split_index_sha256"],
        "reconstruction_metrics": None, "overhead_metrics": None,
        "warning": "Classification validation only. No public-release privacy, efficiency, or causal improvement claims.",
    }
    atomic_json(root / "classification_validation.json", report)
    print(json.dumps({"report": str(root / "classification_validation.json"), **report}, indent=2), flush=True)


if __name__ == "__main__":
    main()

