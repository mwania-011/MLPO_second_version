"""Phase 2C: pinned T2 authorized-path Gaussian receiver-input diagnostic.

No test-set access, training, or independent-Gaussian privacy claim.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import torch
from mlpo_v5.checkpoint_utility import v4_receiver_input
from mlpo_v5.keyed_release import sample_v4_noise,session_from_hidden_state
from security_evaluation.observation_export_r2 import adapter_transform
from security_evaluation.phase2_protocol import sha256
from scripts.calibrate_phase2_gaussian import validation_indices
from security_evaluation.phase2b import atomic_json

CHECKPOINT_SHA="8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74"
SPLIT_SHA="7becfcbb6ee4bba63b987abdbe11e7edd47e346fae78a34af091083b007a9a58"

def verify_inputs(checkpoint:Path,split_path:Path):
    if sha256(checkpoint)!=CHECKPOINT_SHA:
        raise ValueError("checkpoint SHA256 mismatch")
    if sha256(split_path)!=SPLIT_SHA:
        raise ValueError("split SHA256 mismatch")
    val=validation_indices(json.loads(split_path.read_text(encoding="utf-8")))
    if len(val)!=5000:
        raise ValueError("expected exactly 5000 validation examples")
    return val

def validate_grid(grid):
    if not grid or len(set(grid))!=len(grid) or any(not math.isfinite(x) or x<0 for x in grid):
        raise ValueError("noise grid must contain unique finite nonnegative values")
    if 0.0 not in grid:
        raise ValueError("zero additional noise reference is mandatory")
    return [float(x) for x in grid]

def authorized_pair(hidden,operator,noise):
    """Match the trusted exact integer path and V5 authorized unmasking."""
    expected=v4_receiver_input(hidden,operator,noise)
    session=session_from_hidden_state(hidden,operator)
    try:
        public=session.release(noise)
        recovered=session.trusted_input(public,dtype=hidden.dtype)
    finally:
        session.close()
    if expected.shape!=(64,) or expected.dtype!=hidden.dtype or not torch.isfinite(expected).all():
        raise AssertionError("invalid trusted receiver input")
    if not torch.equal(expected,recovered):
        raise AssertionError("zero-noise authorized receiver-input equivalence FAIL")
    return expected

def receiver_inputs(hidden_batch,operator,generator):
    return torch.stack([authorized_pair(h,operator,sample_v4_noise(operator,generator=generator))
                        for h in hidden_batch])

def perturb(receiver_inputs,sigma,seed):
    if receiver_inputs.ndim!=2 or receiver_inputs.shape[1]!=64 or not torch.isfinite(receiver_inputs).all():
        raise ValueError("expected finite 64-dimensional receiver inputs")
    if not math.isfinite(sigma) or sigma<0:
        raise ValueError("invalid Gaussian sigma")
    if sigma==0:
        return receiver_inputs.clone()
    g=torch.Generator(device="cpu").manual_seed(seed)
    return receiver_inputs+sigma*torch.randn(receiver_inputs.shape,dtype=receiver_inputs.dtype,generator=g)

SELECTION_POLICY="largest-utility-feasible-strictly-positive-sigma-v1"
SEED_DERIVATION="MLPO discrete-noise CPU generator seed+5000; Gaussian candidate seed+1009*grid_index+batch_start_offset"

def choose_candidate(rows,target,tolerance):
    """Return all utility-feasible positive sigmas and the largest of them."""
    if (not rows or not math.isfinite(float(target)) or
            not math.isfinite(float(tolerance)) or tolerance<=0):
        raise ValueError("invalid calibration or tolerance")
    seen=set()
    enriched=[]
    for row in rows:
        sigma=float(row["noise_std"])
        accuracy=float(row["validation_accuracy_percent"])
        if (not math.isfinite(sigma) or sigma<0 or sigma in seen or
                not math.isfinite(accuracy) or not 0<=accuracy<=100):
            raise ValueError("invalid or duplicate Gaussian candidate")
        seen.add(sigma)
        enriched.append({"noise_std":sigma,"validation_accuracy_percent":accuracy,
                         "gap_pp":abs(accuracy-target)})
    if 0.0 not in seen:
        raise ValueError("missing zero-noise reference")
    zero=next(r for r in enriched if r["noise_std"]==0)
    if not math.isclose(zero["validation_accuracy_percent"],target,rel_tol=0,abs_tol=1e-9):
        raise ValueError("zero-noise accuracy disagrees with reference")
    eligible=[r for r in enriched if r["noise_std"]>0 and r["gap_pp"]<=tolerance+1e-9]
    selected=max(eligible,key=lambda r:r["noise_std"]) if eligible else None
    return {"status":"MATCHED_NONZERO_VALIDATION_ONLY" if selected else "UNMATCHED_NONZERO",
            "selection_policy":SELECTION_POLICY,
            "zero_noise_reference_accuracy_percent":float(target),
            "validation_target_percent":float(target),"utility_tolerance_pp":float(tolerance),
            "qualifying_nonzero_candidates":eligible,
            "noise_std":selected["noise_std"] if selected else None,
            "validation_accuracy_percent":selected["validation_accuracy_percent"] if selected else None,
            "gap_pp":selected["gap_pp"] if selected else None}

def calibrate(*,checkpoint:Path,split_path:Path,data_root:Path,output:Path,grid,
              device="cpu",seed=20261027,batch_size=128,tolerance_pp=0.5):
    if output.exists():
        raise FileExistsError(output)
    if batch_size<1:
        raise ValueError("batch size must be positive")
    grid=validate_grid(grid)
    val=verify_inputs(checkpoint,split_path)
    from mlpo_v5.verify_receiver_equivalence import _load_frozen_model
    from mlpo_v5.checkpoint_utility_t2 import verify_config
    from training.data import MEAN,STD
    from torchvision import datasets,transforms
    from torch.utils.data import DataLoader,Subset
    model,cfg,_=_load_frozen_model(checkpoint,torch.device(device))
    verify_config(cfg,model)
    dataset=datasets.CIFAR10(str(data_root),train=True,download=False,
        transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)]))
    if len(dataset)!=50000:
        raise ValueError("official CIFAR-10 training partition required")
    loader=DataLoader(Subset(dataset,val),batch_size=batch_size,shuffle=False,num_workers=0)
    noise_gen=torch.Generator(device="cpu").manual_seed(seed+5000)
    totals=[0]*len(grid)
    count=0
    with torch.inference_mode():
        for images,labels in loader:
            raw=model.adapter(model.encoder(images.to(device)))
            hidden=adapter_transform(raw,bound=float(cfg["adapter_bound"]),
                                     temperature=float(cfg["adapter_tanh_temperature"]))
            z=receiver_inputs(hidden.detach().cpu(),model.operator,noise_gen)
            trusted_logits=model.receiver(z.to(device)).detach().cpu()
            # Zero-additional-noise must reproduce the same frozen receiver exactly.
            zero_logits=model.receiver(perturb(z,0,seed).to(device)).detach().cpu()
            if not torch.equal(trusted_logits,zero_logits):
                raise AssertionError("zero-noise logits mismatch")
            for i,sigma in enumerate(grid):
                candidate=perturb(z,sigma,seed+1009*i+count)
                logits=model.receiver(candidate.to(device)).detach().cpu()
                if sigma==0 and not torch.equal(trusted_logits,logits):
                    raise AssertionError("zero-noise prediction gate FAIL")
                totals[i]+=int((logits.argmax(1)==labels).sum())
            count+=len(labels)
    if count!=5000:
        raise AssertionError("incomplete validation evaluation")
    rows=[{"noise_std":s,"validation_accuracy_percent":100*correct/count}
          for s,correct in zip(grid,totals)]
    target=next(r["validation_accuracy_percent"] for r in rows if r["noise_std"]==0)
    selected=choose_candidate(rows,target,tolerance_pp)
    if sha256(checkpoint)!=CHECKPOINT_SHA or sha256(split_path)!=SPLIT_SHA:
        raise RuntimeError("frozen inputs changed")
    report={"schema":"mlpo-phase2c-gaussian-receiver-input-v1",
            "status":selected["status"],"zero_noise_gate":"PASS",
            "comparison_type":"perturbed MLPO authorized receiver inputs; NOT standalone Gaussian",
            "perturbation_point":"after MLPO quantization, projection, discrete noise and V5 authorized unmasking; before receiver",
            "checkpoint_sha256":CHECKPOINT_SHA,"split_sha256":SPLIT_SHA,
            "validation_count":count,"official_test_used":False,"training_performed":False,
            "formal_dp_claim":False,"seed":seed,"candidate_seed":seed,"seed_derivation":SEED_DERIVATION,
            "selection_policy":SELECTION_POLICY,"utility_tolerance_pp":tolerance_pp,
            "grid":grid,"candidate_rows":rows,"qualifying_nonzero_candidates":selected["qualifying_nonzero_candidates"],
            "zero_noise_validation_accuracy_percent":target,"selection":selected}
    atomic_json(output,report)
    return report
