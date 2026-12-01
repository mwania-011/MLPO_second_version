#!/usr/bin/env python3
"""Prepare, preflight, and aggregate paired Stage C adapter-temperature runs. Never launches training."""
from __future__ import annotations
import argparse, hashlib, json, math, statistics, subprocess, sys
from pathlib import Path
from typing import Any

REPO_ID = "mwania-011/MLPO-v4"
BRANCH = "mlpo-v4-improvements"
SEEDS = [20261017, 20261018, 20261019, 20261020, 20261021]
MATRIX_SEED = 71017
STUDY_DIR = Path("configs/temperature_study")
RESULTS_ROOT = Path("results_temperature_study")
EXPECTED_OPERATOR_BLOB = "90890d9812a70cafd1b76c568f5428a77fbbc636"
EXPECTED_ADAPTER_BLOB = "1d7433804ea7bb296ffee5efad1f3dd57207c71e"
EXPECTED_PROTOCOL_BLOBS = {
    "training/train_stage_a.py": "6fe23df54a6939f68bb84144f67333ab33dc61d1",
    "training/train_stage_b.py": "a1e5311afa9cee942c0e7ee02208936e9ee3046b",
    "training/train_stage_c_bounded.py": "fc0e460b4819e4acb45120625478a3e811cd1b27",
    "training/data.py": "a5eff26bcfa817f1a1847e480589e7e3b6051d07",
    "training/common.py": "443805d5f4650d7861d093ce1622bccf852edb15",
}
T_CRITICAL_95 = {1:12.7062047364,2:4.30265272975,3:3.18244630528,4:2.7764451052,5:2.5705818356,6:2.4469118511,7:2.364624251,8:2.306004135,9:2.262157163,10:2.228138852,11:2.20098516,12:2.17881283,13:2.160368656,14:2.144786688,15:2.131449546}
HISTORICAL_STAGE_A_SHA256 = "581f5730ace3e1f8a97d23f19eba38ec9796ebaba4c642783a73b852f882ea47"
HISTORICAL_B1_BUNDLE_SHA256 = "c608ff86f8ff52f738bf4e64aa80c627e39501406230d17e5266d92461285a28"
HISTORICAL_OUTPUTS = {"T1": Path("results_stage_c_diagnostics_20261024"),
                      "T2": Path("results_stage_c_adapter_tanh_T2_20261024")}

def fail(message): raise RuntimeError(message)
def run_git(*args):
    p=subprocess.run(["git",*args],capture_output=True,text=True)
    if p.returncode: fail(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout.strip()
def repo_preflight():
    root=Path(run_git("rev-parse","--show-toplevel")).resolve()
    remote=run_git("remote","get-url","origin").lower().replace(".git","")
    branch=run_git("branch","--show-current")
    if "mwania-011/mlpo-v4" not in remote: fail(f"Wrong repository remote: {remote}; expected {REPO_ID}")
    if branch != BRANCH: fail(f"Wrong branch {branch}; switch to {BRANCH}. Never run on main.")
    op=run_git("rev-parse","HEAD:models/mlpo_operator.py")
    ad=run_git("rev-parse","HEAD:models/adapter.py")
    if op != EXPECTED_OPERATOR_BLOB: fail("Committed MLPO operator differs from audited baseline blob.")
    if ad != EXPECTED_ADAPTER_BLOB: fail("Committed adapter implementation differs from audited baseline blob.")
    if run_git("hash-object","--path=models/mlpo_operator.py","models/mlpo_operator.py") != op: fail("Working-tree MLPO operator differs from HEAD.")
    if run_git("hash-object","--path=models/adapter.py","models/adapter.py") != ad: fail("Working-tree adapter differs from HEAD.")
    for path, expected in EXPECTED_PROTOCOL_BLOBS.items():
        committed = run_git("rev-parse", f"HEAD:{path}")
        working = run_git("hash-object", f"--path={path}", path)
        if committed != expected or working != committed:
            fail(f"Audited training/data protocol changed unexpectedly: {path}")
    return {"root":str(root),"remote":remote,"branch":branch,"operator_blob":op,"adapter_blob":ad,"protocol_blobs":EXPECTED_PROTOCOL_BLOBS}
def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def read_json(path):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc: fail(f"Cannot parse JSON {path}: {exc}")
def write_json_new_or_same(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); content=json.dumps(obj,indent=2)+"\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content: fail(f"Refusing to overwrite non-identical file: {path}")
    else: path.write_text(content,encoding="utf-8")
def torch_load(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size==0: fail(f"Missing/empty checkpoint: {path}")
    try:
        import torch
        return torch.load(path,map_location="cpu",weights_only=False)
    except Exception as exc: fail(f"Cannot load checkpoint {path}: {exc}")
def seed_root(seed): return Path("results")/f"seed_{seed}"
def stage_a_paths(seed):
    root=seed_root(seed)/"stage_a"
    return {"best":root/"best.pt","encoder":root/"encoder.pt","last":root/"last.pt","summary":root/"summary.json","split":seed_root(seed)/"splits"/f"seed_{seed}.json"}
def b1_paths(seed):
    root=seed_root(seed)
    return {"bundle":root/"stage_b1_initialization.pt","best":root/"stage_b1"/"best.pt","last":root/"stage_b1"/"last.pt","summary":root/"stage_b1"/"summary.json"}
def reconstruct_split(seed, val_fraction=.1, data_root="./data"):
    """Reconstruct deterministic indices from local CIFAR-10 labels; never call them recovered."""
    try:
        from torchvision.datasets import CIFAR10
        from training.data import stratified_indices
        dataset = CIFAR10(str(data_root), train=True, download=False)
        train, val = stratified_indices(dataset.targets, seed, val_fraction)
        train2, val2 = stratified_indices(dataset.targets, seed, val_fraction)
    except Exception as exc:
        fail(f"Cannot deterministically reconstruct CIFAR-10 split for seed {seed}: {exc}. Supply the persisted split or local CIFAR-10 data; no download or guessed indices will be used.")
    result = {"seed": seed, "val_fraction": val_fraction,
              "train_indices": list(map(int, train)), "val_indices": list(map(int, val))}
    if result["train_indices"] != list(map(int, train2)) or result["val_indices"] != list(map(int, val2)):
        fail(f"Split generator is not deterministic for seed {seed}")
    targets = list(map(int, dataset.targets))
    for cls in range(10):
        if sum(targets[i] == cls for i in result["train_indices"]) != 4500 or sum(targets[i] == cls for i in result["val_indices"]) != 500:
            fail(f"Reconstructed split class-count invariant failed for class {cls}")
    if set(result["train_indices"]) | set(result["val_indices"]) != set(range(50000)):
        fail(f"Reconstructed split does not cover CIFAR-10 indices 0..49999 for seed {seed}")
    return result

def ensure_historical_split(seed=20261017, val_fraction=.1, data_root="./data"):
    path = stage_a_paths(seed)["split"]
    if path.is_file():
        validate_split(path, seed, val_fraction)
        provenance_path = STUDY_DIR / "historical_split_provenance.json"
        if provenance_path.is_file():
            prior = read_json(provenance_path)
            if prior.get("sha256") == sha256_file(path) and prior.get("seed") == seed:
                return prior
        provenance = {"seed":seed,"path":str(path),"sha256":sha256_file(path),
            "provenance":"recovered_existing_file","generator":"training.data.stratified_indices",
            "generator_source_blob":EXPECTED_PROTOCOL_BLOBS["training/data.py"],
            "invariants":["45000/5000 partition","unique/disjoint indices","complete 0..49999 coverage"]}
        write_json_new_or_same(provenance_path, provenance)
        return provenance
    split = reconstruct_split(seed, val_fraction, data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): fail(f"Refusing to overwrite historical split during reconstruction: {path}")
    path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    validate_split(path, seed, val_fraction)
    provenance = {"seed":seed,"path":str(path),"sha256":sha256_file(path),
        "provenance":"reconstructed_deterministically_not_recovered",
        "generator":"training.data.stratified_indices",
        "generator_source_blob":EXPECTED_PROTOCOL_BLOBS["training/data.py"],
        "seeded_rng":"numpy.random.default_rng(seed)",
        "invariants":["repeatable generation","45000/5000 partition","unique/disjoint indices",
          "complete 0..49999 coverage","4500 train and 500 validation samples per class"],
        "historical_use_caveat":"No original split file/hash was found. This is reconstructed deterministically, not recovered from the historical run."}
    write_json_new_or_same(STUDY_DIR / "historical_split_provenance.json", provenance)
    return provenance

def validate_split(path,seed,val_fraction=.1):
    path=Path(path)
    if not path.is_file(): fail(f"Missing split for seed {seed}: {path}; do not silently regenerate.")
    d=read_json(path)
    if int(d.get("seed",-1)) != seed: fail(f"Split seed mismatch in {path}")
    if abs(float(d.get("val_fraction",-1))-val_fraction)>1e-12: fail(f"Split val_fraction mismatch in {path}")
    tr,va=d.get("train_indices"),d.get("val_indices")
    if not isinstance(tr,list) or not isinstance(va,list): fail(f"Split indices missing in {path}")
    if len(set(tr))!=len(tr) or len(set(va))!=len(va) or set(tr)&set(va): fail(f"Duplicate/overlapping split indices in {path}")
    if len(tr)!=45000 or len(va)!=5000: fail(f"Expected CIFAR-10 45000/5000 split in {path}; got {len(tr)}/{len(va)}")
    if min(tr+va)<0 or max(tr+va)>=50000: fail(f"Out-of-range split indices in {path}")
    return d
def audit_seed_artifacts(seed,require_complete=False):
    ap,bp=stage_a_paths(seed),b1_paths(seed)
    ac=all(ap[k].is_file() for k in ("best","encoder","last","summary"))
    bc=all(bp[k].is_file() for k in ("bundle","best","last","summary"))
    r={"seed":seed,"stage_a":{"complete":ac},"stage_b1":{"complete":bc}}
    r["stage_a"]["partial_artifacts"]=ap["best"].parent.exists() and not ac
    r["stage_b1"]["partial_artifacts"]=(bp["best"].parent.exists() or bp["bundle"].exists()) and not bc
    if ac:
        ck=torch_load(ap["best"]); cfg=ck.get("config",{})
        if int(cfg.get("seed",-1))!=seed or cfg.get("stage")!="A" or int(ck.get("epoch",-1))<0: fail(f"Stage A checkpoint seed/stage/epoch invalid: {ap['best']}")
        if int(cfg.get("matrix_seed",-1))!=MATRIX_SEED: fail(f"Stage A matrix seed mismatch for {seed}")
        enc=torch_load(ap["encoder"])
        if int(enc.get("seed",-1))!=seed or not isinstance(enc.get("encoder_state"),dict): fail(f"Stage A encoder export schema/seed invalid for {seed}")
        model_state=ck.get("model", {})
        validate_tensor_state(model_state, f"Stage A model seed {seed}")
        expected_encoder={k:v for k,v in model_state.items() if not k.startswith("fc.")}
        exported_encoder=enc["encoder_state"]
        if set(expected_encoder)!=set(exported_encoder):
            fail(f"Stage A encoder export keys differ from best checkpoint for seed {seed}")
        import torch
        if any(not torch.equal(expected_encoder[k].cpu(), exported_encoder[k].cpu()) for k in expected_encoder):
            fail(f"Stage A encoder export weights differ from best checkpoint for seed {seed}")
        validate_split(ap["split"],seed,float(cfg.get("val_fraction",.1)))
        r["stage_a"].update({"best_sha256":sha256_file(ap["best"]),"encoder_sha256":sha256_file(ap["encoder"]),"split_sha256":sha256_file(ap["split"]),"config":cfg})
    if bc:
        bundle=torch_load(bp["bundle"]); ck=torch_load(bp["best"]); cfg=ck.get("config",{})
        if int(bundle.get("seed",-1))!=seed: fail(f"B1 bundle seed mismatch for {seed}")
        if int(bundle.get("matrix_seed",-1))!=MATRIX_SEED or int(cfg.get("matrix_seed",-1))!=MATRIX_SEED: fail(f"B1 matrix seed mismatch for {seed}")
        validate_tensor_state(bundle.get("adapter"), f"B1 adapter bundle seed {seed}")
        validate_tensor_state(bundle.get("receiver"), f"B1 receiver bundle seed {seed}")
        model_state=ck.get("model",{})
        validate_tensor_state(model_state,f"B1 best model seed {seed}")
        for part in ("adapter","receiver"):
            prefix=part+"."
            trained={k[len(prefix):]:v for k,v in model_state.items() if k.startswith(prefix)}
            if not trained or set(trained)!=set(bundle[part]):
                fail(f"B1 best checkpoint {part} state keys do not match initialization bundle for seed {seed}")
            if any(tuple(trained[k].shape)!=tuple(bundle[part][k].shape) for k in trained):
                fail(f"B1 best checkpoint {part} tensor shapes do not match initialization bundle for seed {seed}")
        if int(cfg.get("seed",-1))!=seed or cfg.get("stage")!="B1": fail(f"B1 checkpoint config seed/stage invalid for {seed}")
        expected=str(ap["best"]).replace("\\","/"); actual=str(cfg.get("stage_a_checkpoint","")).replace("\\","/")
        if Path(actual).as_posix()!=Path(expected).as_posix(): fail(f"B1 checkpoint used unexpected Stage A path: {actual}")
        if not ap["best"].is_file():
            fail(f"B1 artifacts exist but their referenced Stage A checkpoint is missing: {ap['best']}")
        r["stage_b1"]["stage_a_checkpoint_sha256"]=sha256_file(ap["best"])
        r["stage_b1"].update({"bundle_sha256":sha256_file(bp["bundle"]),"best_sha256":sha256_file(bp["best"]),"bundle_seed":bundle["seed"],"matrix_seed":bundle["matrix_seed"],"adapter_keys":sorted(bundle["adapter"]),"receiver_keys":sorted(bundle["receiver"])})
    if require_complete and (not ac or not bc): fail(f"Seed {seed} lacks complete Stage A/B1 artifacts: {json.dumps(r)}")
    if r["stage_a"]["partial_artifacts"] or r["stage_b1"]["partial_artifacts"]: r["warning"]="Partial artifacts detected; preserve and inspect manually."
    return r
def validate_tensor_state(state, label):
    import torch
    if not isinstance(state, dict) or not state:
        fail(f"{label} state dictionary is missing or empty")
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            fail(f"{label} has a non-tensor state entry: {key!r}")
        if value.numel() == 0 or (value.is_floating_point() and not torch.isfinite(value).all().item()):
            fail(f"{label} has an empty or non-finite tensor: {key}")

def historical_expected_config(label, temp):
    c = load_template("configs/stage_c_bounded.json")
    seed = 20261017
    c.update({"stage":"C","seed":seed,"output_dir":str(HISTORICAL_OUTPUTS[label]).replace("\\","/"),
        "epochs":20,"batch_size":128,"num_workers":0,"device":"cuda",
        "lr":3e-4,"adapter_lr":3e-4,"receiver_lr":3e-4,"weight_decay":5e-4,
        "val_fraction":.1,"matrix_seed":MATRIX_SEED,"amp":False,"receiver_hidden":512,
        "resume":None,"stage_a_checkpoint":str(stage_a_paths(seed)["best"]).replace("\\","/"),
        "initialization_bundle":str(b1_paths(seed)["bundle"]).replace("\\","/"),
        "encoder_lr":1e-5,"adapter_bound":1.0,"encoder_freeze_epochs":5,
        "gradient_clip_norm":1.0,"adapter_tanh_temperature":temp,"validation_releases":5})
    return c

def audit_historical_seed17():
    seed=20261017; ap=stage_a_paths(seed); bp=b1_paths(seed)
    for path in (ap["best"],bp["bundle"]):
        if not path.is_file(): fail(f"Historical seed 20261017 checkpoint-only mode requires {path}; do not retrain or substitute it.")
    a_hash,b_hash=sha256_file(ap["best"]),sha256_file(bp["bundle"])
    if a_hash!=HISTORICAL_STAGE_A_SHA256:
        fail(f"Historical Stage A checkpoint SHA-256 mismatch: expected {HISTORICAL_STAGE_A_SHA256}, got {a_hash}")
    if b_hash!=HISTORICAL_B1_BUNDLE_SHA256:
        fail(f"Historical B1 initialization bundle SHA-256 mismatch: expected {HISTORICAL_B1_BUNDLE_SHA256}, got {b_hash}")
    ck,bundle=torch_load(ap["best"]),torch_load(bp["bundle"]); cfg=ck.get("config",{})
    if int(cfg.get("seed",-1))!=seed or cfg.get("stage")!="A" or int(cfg.get("matrix_seed",-1))!=MATRIX_SEED:
        fail("Historical Stage A checkpoint seed/stage/matrix-seed metadata mismatch.")
    if int(ck.get("epoch",-1))+1!=190 or not isinstance(ck.get("model"),dict):
        fail("Historical Stage A checkpoint must be epoch 190 and contain a model state.")
    validate_tensor_state(ck["model"],"historical Stage A model")
    if int(bundle.get("seed",-1))!=seed or int(bundle.get("matrix_seed",-1))!=MATRIX_SEED:
        fail("Historical B1 bundle seed/matrix-seed mismatch.")
    validate_tensor_state(bundle.get("adapter"),"historical B1 adapter")
    validate_tensor_state(bundle.get("receiver"),"historical B1 receiver")
    runs={}
    for label,temp in (("T1",1.0),("T2",2.0)):
        expected=historical_expected_config(label,temp); run=stage_c_run_dir(expected)
        for name in ("history.json","summary.json","initialization_audit.json","last.pt"):
            if not (run/name).is_file(): fail(f"Historical {label} run provenance incomplete: missing {run/name}; saved config cannot be checked without last.pt.")
        validate_saved_run_config(torch_load(run/"last.pt").get("config"),expected,seed,temp)
        summary=read_json(run/"summary.json")
        if int(summary.get("seed",-1))!=seed or summary.get("stage")!="C": fail(f"Historical {label} summary seed/stage mismatch.")
        audit=read_json(run/"initialization_audit.json")
        if audit!=summary.get("initialization_audit",{}): fail(f"Historical {label} initialization_audit.json differs from summary.json.")
        sa=audit.get("stage_a_encoder",{}); b1=audit.get("b1_initialization_bundle",{})
        if sa.get("file_sha256")!=a_hash or sa.get("source_matches_loaded_encoder") is not True:
            fail(f"Historical {label} Stage A audit hash/encoder match failed.")
        if b1.get("file_sha256")!=b_hash or b1.get("adapter_source_matches_loaded") is not True or b1.get("receiver_source_matches_loaded") is not True:
            fail(f"Historical {label} B1 audit hash/loaded-state match failed.")
        if b1.get("seed_matches") is not True or b1.get("matrix_seed_matches") is not True:
            fail(f"Historical {label} B1 seed/matrix-seed audit failed.")
        runs[label]={"output_dir":str(HISTORICAL_OUTPUTS[label]),"saved_config_verified":True}
    return {"seed":seed,"mode":"audited_historical_checkpoint_only","stage_a_best_sha256":a_hash,
        "stage_a_epoch":190,"b1_bundle_sha256":b_hash,"stage_a_auxiliary_outputs_required":False,
        "b1_training_directory_required":False,"runs":runs}

def load_template(path):
    if not Path(path).is_file(): fail(f"Required config missing: {path}")
    return read_json(path)
def prepare():
    identity=repo_preflight(); at=load_template("configs/stage_a.json"); bt=load_template("configs/stage_b1.json"); ct=load_template("configs/stage_c_bounded.json")
    inventory=[]
    for seed in SEEDS:
        a=audit_historical_seed17() if seed==20261017 else audit_seed_artifacts(seed)
        inventory.append(a)
        if seed!=20261017 and (a["stage_a"]["partial_artifacts"] or a["stage_b1"]["partial_artifacts"]):
            fail(f"Seed {seed} has partial artifacts. Inspect manually; no overwrite attempted.")
        if seed==20261017:
            ensure_historical_split(seed,float(at.get("val_fraction",.1)),ct.get("data_root","./data"))
        if stage_a_paths(seed)["split"].is_file():
            # Do not let the training script silently reuse a malformed/stale split.
            validate_split(stage_a_paths(seed)["split"], seed, float(at.get("val_fraction", .1)))
        if seed != 20261017 and not a["stage_a"]["complete"]:
            c=dict(at); c.update({"stage":"A","seed":seed,"output_dir":"./results","matrix_seed":MATRIX_SEED,"resume":None})
            write_json_new_or_same(STUDY_DIR/f"stage_a_seed_{seed}.json",c)
        if seed != 20261017 and not a["stage_b1"]["complete"]:
            c=dict(bt); c.update({"stage":"B1","seed":seed,"output_dir":"./results","matrix_seed":MATRIX_SEED,"stage_a_checkpoint":str(stage_a_paths(seed)["best"]).replace("\\","/"),"resume":None})
            write_json_new_or_same(STUDY_DIR/f"stage_b1_seed_{seed}.json",c)
    manifest={"repository":REPO_ID,"branch":BRANCH,"matrix_seed":MATRIX_SEED,"seeds":SEEDS,"temperatures":[1.0,2.0],"stage_c_runs":{},"historical_seed_20261017_mode":"audited_historical_checkpoint_only","notes":"Seed 20261017 is never retrained. Stage A/B1 checkpoint hashes and Stage C saved configs/audits are validated. Missing split indices are deterministically reconstructed from local CIFAR-10 labels and recorded as reconstructed, not recovered."}
    for seed in SEEDS:
        manifest["stage_c_runs"][str(seed)]={}
        for temp,label in ((1.0,"T1"),(2.0,"T2")):
            if seed==20261017: out=Path("results_stage_c_diagnostics_20261024") if label=="T1" else Path("results_stage_c_adapter_tanh_T2_20261024")
            else: out=RESULTS_ROOT/label
            c=dict(ct); c.update({"stage":"C","seed":seed,"output_dir":str(out).replace("\\","/"),"epochs":20,"batch_size":128,"num_workers":0,"device":"cuda","lr":3e-4,"adapter_lr":3e-4,"receiver_lr":3e-4,"weight_decay":5e-4,"val_fraction":.1,"matrix_seed":MATRIX_SEED,"amp":False,"receiver_hidden":512,"resume":None,"stage_a_checkpoint":str(stage_a_paths(seed)["best"]).replace("\\","/"),"initialization_bundle":str(b1_paths(seed)["bundle"]).replace("\\","/"),"encoder_lr":1e-5,"adapter_bound":1.0,"encoder_freeze_epochs":5,"gradient_clip_norm":1.0,"adapter_tanh_temperature":temp,"validation_releases":5})
            cfg_path=STUDY_DIR/f"stage_c_seed_{seed}_{label}.json"; write_json_new_or_same(cfg_path,c)
            manifest["stage_c_runs"][str(seed)][label]={"config":str(cfg_path).replace("\\","/"),"output_dir":str(out).replace("\\","/"),"temperature":temp}
    write_json_new_or_same(STUDY_DIR/"study_manifest.json",manifest)
    return {"identity":identity,"artifact_inventory":inventory,"configs_dir":str(STUDY_DIR),"manifest":str(STUDY_DIR/"study_manifest.json")}
def stage_split_copy(canonical,dest,seed):
    canonical,dest=Path(canonical),Path(dest); validate_split(canonical,seed)
    raw=canonical.read_bytes(); dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.read_bytes()!=raw: fail(f"Existing split differs; refusing overwrite: {dest}")
    if not dest.exists(): dest.write_bytes(raw)
    if dest.read_bytes()!=raw: fail(f"Staged split is not byte-identical to canonical split: {dest}")
    return {"path":str(dest),"sha256":sha256_file(dest),"byte_identical":True}

def prepare_splits():
    repo_preflight(); copied=[]
    for seed in SEEDS:
        if seed==20261017:
            template=load_template("configs/stage_c_bounded.json")
            ensure_historical_split(seed,float(template.get("val_fraction",.1)),template.get("data_root","./data"))
        canonical=stage_a_paths(seed)["split"]; validate_split(canonical,seed)
        for label in ("T1","T2"):
            cfg=read_json(STUDY_DIR/f"stage_c_seed_{seed}_{label}.json")
            dest=Path(cfg["output_dir"])/f"seed_{seed}"/"splits"/f"seed_{seed}.json"
            copied.append({"seed":seed,"temperature":label,**stage_split_copy(canonical,dest,seed)})
    return {"copied_or_verified":copied}
def inventory():
    rows=[]
    for seed in SEEDS:
        try:
            row=audit_historical_seed17() if seed==20261017 else audit_seed_artifacts(seed)
        except Exception as exc:
            row={"seed":seed,"audit_error":str(exc),"status":"failed_closed"}
        rows.append(row)
    split=stage_a_paths(20261017)["split"]
    if rows and rows[0].get("seed")==20261017:
        rows[0]["historical_split"]={"path":str(split),"status":"present; provenance to validate" if split.is_file() else "missing; reconstruction requires local CIFAR-10 labels"}
    return {"identity":repo_preflight(),"artifacts":rows,"note":"Inventory reports per-seed audit errors without masking them; prepare/preflight remain fail-closed."}
def stage_c_run_dir(cfg): return Path(cfg["output_dir"])/f"seed_{int(cfg['seed'])}"/"stage_c"
def assert_pair_configs_match(t1, t2, seed):
    a, b = dict(t1), dict(t2)
    for key in ("adapter_tanh_temperature", "output_dir"):
        a.pop(key, None); b.pop(key, None)
    if a != b:
        changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        fail(f"Pair config mismatch seed {seed}: {changed}")

def preflight():
    identity=repo_preflight(); manifest=read_json(STUDY_DIR/"study_manifest.json")
    if manifest.get("repository")!=REPO_ID or manifest.get("branch")!=BRANCH: fail("Manifest repository/branch mismatch.")
    audits={}
    for seed in SEEDS:
        audits[str(seed)]=audit_historical_seed17() if seed==20261017 else audit_seed_artifacts(seed,True)
        cfgs={}; splits={}; init_hashes={}
        for label,temp in (("T1",1.0),("T2",2.0)):
            cfg_path=Path(manifest["stage_c_runs"][str(seed)][label]["config"]); c=read_json(cfg_path)
            if int(c.get("seed",-1))!=seed or float(c.get("adapter_tanh_temperature",-1))!=temp: fail(f"Seed/temperature mismatch: {cfg_path}")
            if c.get("stage")!="C" or int(c.get("epochs",-1))!=20 or int(c.get("encoder_freeze_epochs",-1))!=5: fail(f"Stage/epoch/freeze mismatch: {cfg_path}")
            expected_settings = {
                "seed": seed, "batch_size": 128, "num_workers": 0, "device": "cuda",
                "lr": 3e-4, "encoder_lr": 1e-5, "adapter_lr": 3e-4, "receiver_lr": 3e-4,
                "weight_decay": 5e-4, "val_fraction": 0.1, "matrix_seed": MATRIX_SEED,
                "amp": False, "receiver_hidden": 512, "adapter_bound": 1.0,
                "gradient_clip_norm": 1.0, "validation_releases": 5, "resume": None,
                "data_root": load_template("configs/stage_c_bounded.json").get("data_root", "./data"),
            }
            for key, val in expected_settings.items():
                actual = c.get(key, None)
                if key in ("lr","encoder_lr","adapter_lr","receiver_lr","weight_decay","val_fraction","adapter_bound","gradient_clip_norm"):
                    try: matches = float(actual) == float(val)
                    except (TypeError, ValueError): matches = False
                else:
                    matches = actual == val
                if not matches: fail(f"{key} mismatch: {cfg_path}: {actual!r} != {val!r}")
            if "dataset" in c and str(c["dataset"]).lower() not in ("cifar10", "cifar-10"):
                fail(f"Unsupported dataset setting in {cfg_path}: {c['dataset']!r}")
            if Path(c["stage_a_checkpoint"])!=stage_a_paths(seed)["best"] or Path(c["initialization_bundle"])!=b1_paths(seed)["bundle"]: fail(f"Wrong initialization paths in {cfg_path}")
            out=stage_c_run_dir(c)
            if seed == 20261017:
                # This is a historical completed pair; validate it, never rerun or overwrite it.
                if not (out / "history.json").is_file() or not (out / "summary.json").is_file():
                    fail(f"Historical seed-20261017 run is incomplete or path is wrong: {out}")
            elif out.exists() and any(out.iterdir()):
                fail(f"Output already contains files; refusing overwrite: {out}")
            split=Path(c["output_dir"])/f"seed_{seed}"/"splits"/f"seed_{seed}.json"
            validate_split(stage_a_paths(seed)["split"],seed); validate_split(split,seed)
            splits[label]=sha256_file(split)
            init_hashes[label]={"stage_a":sha256_file(Path(c["stage_a_checkpoint"])),"b1":sha256_file(Path(c["initialization_bundle"]))}
            cfgs[label]=c
        assert_pair_configs_match(cfgs["T1"], cfgs["T2"], seed)
        if splits["T1"]!=splits["T2"]: fail(f"Pair split hashes differ for seed {seed}")
        if init_hashes["T1"]!=init_hashes["T2"]: fail(f"Pair initialization hashes differ for seed {seed}")
        if seed==20261017:
            provenance_path=STUDY_DIR/"historical_split_provenance.json"
            if not provenance_path.is_file(): fail("Historical split provenance missing. Run prepare/prepare-splits to reconstruct deterministically or supply the original split.")
            provenance=read_json(provenance_path)
            if provenance.get("provenance") not in ("reconstructed_deterministically_not_recovered","recovered_existing_file"):
                fail("Unrecognized historical split provenance; refusing to claim matched data.")
            history_metrics(seed,"T1",1.0,manifest["stage_c_runs"][str(seed)]["T1"])
            history_metrics(seed,"T2",2.0,manifest["stage_c_runs"][str(seed)]["T2"])
    return {"identity":identity,"artifact_audits":audits,"pairing":"T1/T2 staged split hashes, configs, and initialization hashes verified; historical split provenance is explicitly labeled","new_seed_outputs_empty":True,"historical_seed20261017_pair_validated":True,"historical_split_provenance":read_json(STUDY_DIR/"historical_split_provenance.json")}
def validate_saved_run_config(saved, expected, seed, temp):
    if not isinstance(saved, dict):
        fail(f"Checkpoint config missing for seed {seed}, T={temp}")
    defaults={"adapter_tanh_temperature":1.0,"validation_releases":5,"resume":None}
    keys=("stage","seed","epochs","batch_size","num_workers","lr","adapter_lr","receiver_lr",
          "weight_decay","val_fraction","matrix_seed","amp","receiver_hidden","resume",
          "encoder_lr","adapter_bound","encoder_freeze_epochs","gradient_clip_norm",
          "adapter_tanh_temperature","validation_releases","data_root","dataset","optimizer","scheduler","device")
    for key in keys:
        a=saved.get(key,defaults.get(key))
        b=expected.get(key,defaults.get(key))
        if key=="seed":
            a,b=int(a),int(b)
        elif key in ("stage","amp","resume","data_root","device"):
            pass
        elif a is not None and b is not None:
            try:
                a,b=float(a),float(b)
            except (TypeError,ValueError):
                pass
        if a != b:
            fail(f"Saved run config mismatch for seed {seed}, T={temp}, key={key}: {a!r} != {b!r}")
    for key in ("output_dir","stage_a_checkpoint","initialization_bundle"):
        a=Path(str(saved.get(key,""))).as_posix()
        b=Path(str(expected.get(key,""))).as_posix()
        if a != b:
            fail(f"Saved run path mismatch for seed {seed}, T={temp}, key={key}: {a!r} != {b!r}")

def history_metrics(seed,label,temp,entry):
    cfg=read_json(entry["config"])
    if float(cfg.get("adapter_tanh_temperature",-1))!=temp: fail(f"Wrong temperature in {entry['config']}")
    run=stage_c_run_dir(cfg); hp=run/"history.json"; sp=run/"summary.json"; lp=run/"last.pt"
    if not hp.is_file() or not sp.is_file() or not lp.is_file(): fail(f"Missing completed run: {hp} / {sp} / {lp}")
    checkpoint=torch_load(lp)
    validate_saved_run_config(checkpoint.get("config"),cfg,seed,temp)
    hist=read_json(hp); summary=read_json(sp)
    if int(summary.get("seed",-1)) != seed or summary.get("stage") != "C":
        fail(f"Run summary seed/stage mismatch: {sp}")
    audit=summary.get("initialization_audit",{})
    stage_audit=audit.get("stage_a_encoder",{})
    bundle_audit=audit.get("b1_initialization_bundle",{})
    expected_stage_a_hash=sha256_file(Path(cfg["stage_a_checkpoint"]))
    expected_bundle_hash=sha256_file(Path(cfg["initialization_bundle"]))
    if stage_audit.get("file_sha256") != expected_stage_a_hash or stage_audit.get("source_matches_loaded_encoder") is not True:
        fail(f"Stage A encoder audit missing/mismatched in {sp}")
    if bundle_audit.get("file_sha256") != expected_bundle_hash or bundle_audit.get("adapter_source_matches_loaded") is not True or bundle_audit.get("receiver_source_matches_loaded") is not True:
        fail(f"B1 initialization bundle audit missing/mismatched in {sp}")
    if bundle_audit.get("seed_matches") is not True or bundle_audit.get("matrix_seed_matches") is not True:
        fail(f"B1 initialization seed/matrix audit mismatch in {sp}")
    if len(hist)!=20 or [int(r["epoch"]) for r in hist]!=list(range(1,21)): fail(f"Expected 20 epochs in {hp}")
    vals=[float(r["val_accuracy"]) for r in hist]; bi=max(range(20),key=lambda i:vals[i])
    declines=[(vals[i-1]-vals[i],i,i+1) for i in range(1,20)]
    decline,fe,te=max(declines,default=(0,None,None))
    if decline < 0: decline,fe,te=0.0,None,None
    final=hist[-1]; rep=final.get("representation_diagnostics",{}); mr=final.get("validation_multi_release") or {}
    best_mr=(hist[bi].get("validation_multi_release") or {})
    releases=mr.get("release_accuracies")
    if releases is not None and len(releases)!=5: fail(f"Expected 5 validation releases at final epoch: {hp}")
    return {"seed":seed,"temperature":temp,"label":label,"best_validation_accuracy":vals[bi],"best_epoch":bi+1,"final_validation_accuracy":vals[-1],"mean_validation_accuracy_epochs_16_20":statistics.mean(vals[15:20]),"largest_consecutive_epoch_decline":decline,"largest_decline_from_epoch":fe,"largest_decline_to_epoch":te,"final_adapter_saturation_fraction":rep.get("adapter_tanh_saturation_fraction_abs_ge_0_95"),"final_global_clipping_frequency":final.get("gradient_clip_fraction"),"mean_global_clipping_frequency_epochs_1_20":statistics.mean(float(r.get("gradient_clip_fraction",0.0)) for r in hist),"best_epoch_multi_release_accuracy_mean":best_mr.get("mean_single_release_accuracy"),"best_epoch_multi_release_accuracy_std":best_mr.get("std_release_accuracy"),"final_epoch_multi_release_accuracy_mean":mr.get("mean_single_release_accuracy"),"final_epoch_multi_release_accuracy_std":mr.get("std_release_accuracy"),"final_epoch_release_accuracies":releases,"history_sha256":sha256_file(hp),"summary_sha256":sha256_file(sp),"initialization_audit":summary.get("initialization_audit"),"source_path":str(run)}
def paired_summary(rows,metric):
    vals=[float(r[metric]) for r in rows if r.get(metric) is not None]; n=len(vals)
    if not n:return {"n_training_seed_pairs":0,"mean":None,"sd":None,"median":None,"min":None,"max":None,"ci95_t":None}
    mean=statistics.mean(vals); sd=statistics.stdev(vals) if n>1 else None; ci=None
    if n>=2:
        t=T_CRITICAL_95.get(n-1,1.9599639845); half=t*sd/math.sqrt(n)
        ci={"lower":mean-half,"upper":mean+half,"method":"two-sided paired-difference t interval, df=n-1","interpretation":"exploratory/descriptive; only five training seeds"}
    return {"n_training_seed_pairs":n,"mean":mean,"sd":sd,"median":statistics.median(vals),"min":min(vals),"max":max(vals),"ci95_t":ci}
def aggregate():
    repo_preflight(); manifest=read_json(STUDY_DIR/"study_manifest.json"); runs=[]; paired=[]
    for seed in SEEDS:
        pair={}
        for label,temp in (("T1",1.0),("T2",2.0)):
            entry=manifest["stage_c_runs"][str(seed)][label]; row=history_metrics(seed,label,temp,entry); runs.append(row); pair[label]=row
        metrics=["best_validation_accuracy","final_validation_accuracy","mean_validation_accuracy_epochs_16_20","largest_consecutive_epoch_decline","final_adapter_saturation_fraction","final_global_clipping_frequency","mean_global_clipping_frequency_epochs_1_20","best_epoch_multi_release_accuracy_mean","best_epoch_multi_release_accuracy_std","final_epoch_multi_release_accuracy_mean","final_epoch_multi_release_accuracy_std"]
        d={"seed":seed}
        for m in metrics:
            x,y=pair["T1"].get(m),pair["T2"].get(m); d[m+"_T2_minus_T1"]=None if x is None or y is None else float(y)-float(x)
        paired.append(d)
    desc={k:paired_summary(paired,k) for k in paired[0] if k!="seed"}
    result={"study":"paired Stage C adapter temperature T2 minus T1","repository":REPO_ID,"branch":BRANCH,"seeds":SEEDS,"training_seed_pairs":len(SEEDS),"per_run":runs,"paired_differences_T2_minus_T1":paired,"paired_difference_descriptive_statistics":desc,"inference_note":"Independent units are paired training seeds, not stochastic validation releases. The unadjusted t intervals are exploratory at n=5, are not multiplicity-adjusted across endpoints, and do not establish generalization."}
    out=Path("reports/temperature_study_results.json")
    if out.exists(): fail(f"Refusing to overwrite existing report: {out}; archive it manually first.")
    write_json_new_or_same(out,result)
    return {"result_path":str(out),"paired_summary":desc,"n_pairs":len(paired)}
def main():
    p=argparse.ArgumentParser(); p.add_argument("command",choices=["inventory","prepare","prepare-splits","preflight","aggregate"]); args=p.parse_args()
    try:
        fn={"inventory":inventory,"prepare":prepare,"prepare-splits":prepare_splits,"preflight":preflight,"aggregate":aggregate}[args.command]
        print(json.dumps(fn(),indent=2,default=str)); return 0
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr); return 2
if __name__=="__main__": raise SystemExit(main())
