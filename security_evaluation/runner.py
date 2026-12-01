"""Orchestrate artifact-safe security validation without retraining the target classifier."""
from __future__ import annotations
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from .config import DEFAULTS, REQUIRED_OUTPUTS, canonical_json, config_hash, environment_manifest, sha256_file, write_json_new, load_json, make_output_dir, latest_output_dir, verify_resume_artifact
from .correctness import run_correctness_tests, evaluate_bounded_error_sufficient_condition
from .models import load_models, cifar_datasets, batch_loader, collect_protected, collect_candidate_states, collect_baseline_logits
from .attacks import candidate_testing, repeated_release_attack, reconstruction_attacks, attribute_inference_status
from .attribute_inference import run_attribute_inference
from .benchmarks import run_efficiency
from .metrics import bootstrap_mean_ci
from .modular_solver import solve_bounded_modular

EXPERIMENT_FILES = {
 "correctness":"correctness_tests.json","candidate":"candidate_recovery.json","state":"state_recovery.json",
 "reconstruction":"reconstruction.json","attribute":"attribute_inference.json","repeated":"repeated_release.json",
 "utility":"utility_comparison.json","efficiency":"efficiency.json","statistics":"statistical_summary.json",
}

def _write_result(out, name, value, chash):
    path=out/name
    payload={"configuration_sha256":chash,**value}
    digest=write_json_new(path,payload)
    write_json_new(Path(str(path)+".sha256.json"),{"configuration_sha256":chash,"artifact_sha256":digest,
        "status":payload.get("status","NOT_RUN"),"artifact_bytes":path.stat().st_size})
    return payload

def _read_completed(out, name, chash, resume):
    path=out/name
    if not resume or not path.exists(): return None
    value=verify_resume_artifact(path,chash)
    if value is None: return None
    sidecar=Path(str(path)+".sha256.json")
    if not sidecar.is_file(): raise RuntimeError(f"Existing result has no immutable hash sidecar; refusing to skip or overwrite: {path}")
    meta=load_json(sidecar)
    if meta.get("configuration_sha256")!=chash or meta.get("artifact_sha256")!=sha256_file(path) or meta.get("status")!=value.get("status"):
        raise RuntimeError(f"Existing result failed hash-sidecar verification; refusing to skip or overwrite: {path}")
    if value.get("status")=="NOT_RUN": return None
    return value

def _status(value): return value.get("status","NOT_RUN") if isinstance(value,dict) else "NOT_RUN"

def _blocked(reason):
    return {"status":"BLOCKED","reason":str(reason)}

def _read_existing_record(path):
    p=Path(path)
    if not p.is_file(): return {"status":"BLOCKED","path":str(p),"reason":"Existing evaluation record is not present in this checkout."}
    try:
        value=json.loads(p.read_text(encoding="utf-8"))
        return {"status":"PASS","path":str(p),"sha256":sha256_file(p),"record":value}
    except Exception as exc:
        return {"status":"BLOCKED","path":str(p),"sha256":sha256_file(p),"reason":f"Record exists but could not be parsed: {exc}"}

def _find_global_checkpoint(summary_path):
    p=Path(summary_path)
    if not p.is_file(): return {"status":"BLOCKED","reason":f"Archived summary not found: {p}"}
    try: summary=json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc: return {"status":"BLOCKED","reason":f"Cannot parse archived summary: {exc}"}
    candidates=[]
    def visit(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if isinstance(v,str) and v.lower().endswith(".pt") and any(word in k.lower() for word in ("checkpoint","path","file","model")):
                    q=Path(v)
                    candidates.append(q)
                    if not q.is_absolute():
                        candidates.extend([Path.cwd()/q,p.parent/q,p.parent.parent/q])
                else: visit(v)
        elif isinstance(x,list):
            for v in x: visit(v)
    visit(summary)
    candidates.extend(p.parent.rglob("*.pt"))
    checked=[]
    for q in candidates:
        if q.is_file() and q not in [Path(x["path"]) for x in checked]:
            try:
                ck=torch.load(q,map_location="cpu",weights_only=False)
                valid=isinstance(ck,dict) and isinstance(ck.get("model"),dict)
                checked.append({"path":str(q),"sha256":sha256_file(q),"has_model_state":valid,"epoch":ck.get("epoch") if isinstance(ck,dict) else None})
                if valid and (ck.get("epoch") in (13,14) or "epoch14" in str(q).lower()):
                    return {"status":"PASS","summary_path":str(p),"summary_sha256":sha256_file(p),"checkpoint":checked[-1],"summary_keys":sorted(summary.keys())}
            except Exception as exc: checked.append({"path":str(q),"error":str(exc)})
    return {"status":"BLOCKED","summary_path":str(p),"summary_sha256":sha256_file(p),"reason":"Could not verify an associated epoch-14 checkpoint from summary metadata and archive candidates.","candidates_checked":checked,"summary_keys":sorted(summary.keys()) if isinstance(summary,dict) else []}

def _accuracy(logits, labels, seed, reps):
    pred=logits.argmax(1); correct=(pred==labels).numpy().astype(float)
    return {"accuracy":float(correct.mean()),"correct":int(correct.sum()),"n":len(correct),"ci":bootstrap_mean_ci(correct,seed,reps),"predictions":pred}

@torch.no_grad()
def _protected_multi_release_utility(model, loader, device, releases, seed, reps):
    model.eval(); per_release=[]; all_probs=[]; all_preds=[]; labels_all=None
    for r in range(releases):
        gen=torch.Generator(device="cpu").manual_seed(int(seed)+r*100003)
        batch_probs=[]; batch_preds=[]; batch_labels=[]
        for x,y in loader:
            x=x.to(device); y=y.to(device)
            logits=model(x,noise_generator=gen)
            batch_probs.append(torch.softmax(logits,dim=1).cpu())
            batch_preds.append(logits.argmax(1).cpu()); batch_labels.append(y.cpu())
        probs=torch.cat(batch_probs); preds=torch.cat(batch_preds); ys=torch.cat(batch_labels)
        per_release.append(float((preds==ys).float().mean()))
        all_probs.append(probs); all_preds.append(preds); labels_all=ys
    pred_tensor=torch.stack(all_preds); prob_tensor=torch.stack(all_probs)
    modal=torch.mode(pred_tensor,dim=0).values
    mean_prob=prob_tensor.mean(0).argmax(1)
    majority=(modal==labels_all).numpy().astype(float)
    probavg=(mean_prob==labels_all).numpy().astype(float)
    single=np.asarray(per_release,dtype=float)
    return {"n_test_samples":int(len(labels_all)),"release_count":releases,
        "mean_single_release_accuracy":float(single.mean()),"std_release_accuracy":float(single.std(ddof=1)) if len(single)>1 else 0.0,
        "release_accuracies":single.tolist(),"majority_vote_accuracy":float(majority.mean()),
        "majority_vote_ci":bootstrap_mean_ci(majority,seed+2001,reps),
        "probability_averaging_accuracy":float(probavg.mean()),
        "probability_averaging_ci":bootstrap_mean_ci(probavg,seed+2002,reps),
        "note":"Repeated releases are evaluated on the same test examples; release count is not an independent sample size."}

def _run_model_experiments(out, cfg, chash, device, resume):
    results={}
    needed=[key for key,file in EXPERIMENT_FILES.items() if key not in ("correctness","attribute","statistics") and _read_completed(out,file,chash,resume) is None]
    if not needed: return results
    try:
        baseline,protected,stage_a_ck,protected_ck,hashes=load_models(cfg,device)
        train_ds,test_ds=cifar_datasets(cfg["data_root"],download=bool(cfg.get("download_data",False)))
        hashes.update({"global_multirelease_checkpoint_audit":_find_global_checkpoint(cfg["global_multirelease_summary"])})
        n=min(int(cfg["max_eval_samples"]),len(test_ds))
        test_loader=batch_loader(test_ds,range(n),batch_size=128,workers=0,seed=cfg["seed"])
        observed=collect_protected(protected,test_loader,device,seed=cfg["seed"],keep_images=False)
        baseline_out=collect_baseline_logits(baseline,test_loader,device)
        # Candidate decoys are from the training partition only, never from official test.
        cand_n=min(max(int(max(cfg["candidate_sizes"])),1024),len(train_ds))
        cand_loader=batch_loader(train_ds,range(cand_n),batch_size=128,workers=0,seed=cfg["seed"])
        candidate=collect_candidate_states(protected,cand_loader,device)
        candidate_public=collect_baseline_logits(baseline,cand_loader,device)
        # Closed-world target candidates are recomputed from their candidate inputs using
        # the public target model; observed truth fields are never used to construct a gallery.
        target_candidate=collect_candidate_states(protected,test_loader,device)
        x_repeated=torch.stack([test_ds[i][0] for i in range(min(128,len(test_ds)))])
        y_repeated=torch.tensor([int(test_ds[i][1]) for i in range(min(128,len(test_ds)))])
        for key,file in EXPERIMENT_FILES.items():
            if key in ("correctness","attribute","statistics"): continue
            if _read_completed(out,file,chash,resume) is not None: continue
            try:
                if key=="candidate":
                    value=candidate_testing(protected,observed,candidate["states"],candidate["u"],candidate["labels"],cfg["candidate_sizes"],cfg["top_k"],cfg["seed"],max_targets=min(256,n),target_candidate_states=target_candidate["states"],target_candidate_u=target_candidate["u"],target_public_classes=baseline_out["logits"].argmax(1),candidate_public_classes=candidate_public["logits"].argmax(1))
                elif key=="state":
                    candidate_path=out/"candidate_recovery.json"
                    candidate_result=load_json(candidate_path) if candidate_path.is_file() else {}
                    max_solver=int(cfg.get("solver_max_instances",16))
                    timeout_ms=int(cfg.get("solver_timeout_ms",1000))
                    rlimit=int(cfg.get("solver_rlimit",100000))
                    solver_rows=[]
                    y_residues=torch.remainder(torch.round(observed["z"]*int(protected.operator.q)).long(),int(protected.operator.q))
                    true_states=observed["quantized_state"]
                    matrix=protected.operator.A.T.detach().cpu().numpy()
                    support=[int(v) for v in protected.operator.noise_values.detach().cpu().tolist()]
                    for i in range(min(max_solver,len(y_residues))):
                        row=solve_bounded_modular(matrix,y_residues[i].cpu().numpy(),q=int(protected.operator.q),
                            noise_values=support,timeout_ms=timeout_ms,rlimit=rlimit)
                        row["evaluation_index"]=i
                        if row.get("status")=="SAT":
                            estimate=torch.tensor(row["state"],dtype=torch.int64)
                            row["exact_state_recovery"]=bool(torch.equal(estimate,true_states[i].cpu()))
                            row["coordinate_accuracy"]=float((estimate==true_states[i].cpu()).float().mean())
                        else:
                            row["exact_state_recovery"]=None
                            row["coordinate_accuracy"]=None
                        solver_rows.append(row)
                    sat_rows=[r for r in solver_rows if r.get("status")=="SAT"]
                    timed=[r for r in solver_rows if r.get("status")=="TIMEOUT_OR_UNKNOWN"]
                    exact=[r for r in sat_rows if r.get("exact_state_recovery") is True]
                    solver_status=("BLOCKED" if solver_rows and all(r.get("status")=="BLOCKED" for r in solver_rows)
                        else ("PASS" if solver_rows and all(r.get("status") in ("SAT","UNSAT") for r in solver_rows) else "PARTIAL"))
                    value={"status":"PASS" if candidate_result.get("status")=="PASS" or (solver_rows and any(r.get("status")!="BLOCKED" for r in solver_rows)) else "BLOCKED",
                        "candidate_implementation_status":candidate_result.get("status","BLOCKED"),
                        "solver_implementation_status":"PASS" if solver_status in ("PASS","PARTIAL") else "BLOCKED",
                        "security_outcome":"ATTACK_SUCCESS_OBSERVED" if exact else ("NO_EXACT_RECOVERY_IN_SOLVED_WITNESSES" if sat_rows else "NOT_ESTABLISHED"),
                        "candidate_restricted_attack":{"status":candidate_result.get("status","BLOCKED"),
                            "n_targets":candidate_result.get("n_targets"),
                            "candidate_state_recovery_by_set_size":[{"candidate_set_size":r.get("candidate_set_size"),
                                "top_ranked_candidate_exact_state_match":r.get("exact_quantized_state_match_of_top_ranked_candidate"),
                                "top1_identification":r.get("top1_identification"),"chance_top1":r.get("chance_top1")}
                                for r in candidate_result.get("candidate_results",[])],
                            "scope":"Closed-world identification: the target is inserted into a gallery and is not general unrestricted state inversion."},
                        "solver_based_single_release_recovery":{"status":solver_status,"n_attempted":len(solver_rows),
                            "n_sat_feasible_witnesses":len(sat_rows),"n_unsat":sum(r.get("status")=="UNSAT" for r in solver_rows),
                            "n_timeouts_or_unknown":len(timed),"n_exact_state_recoveries":len(exact),
                            "exact_state_recovery_rate_among_all_attempts":len(exact)/len(solver_rows) if solver_rows else None,
                            "exact_state_recovery_rate_among_sat_witnesses":len(exact)/len(sat_rows) if sat_rows else None,
                            "mean_runtime_seconds":float(np.mean([r["runtime_seconds"] for r in solver_rows])) if solver_rows else None,
                            "total_runtime_seconds":float(np.sum([r["runtime_seconds"] for r in solver_rows])) if solver_rows else 0.0,
                            "mean_runtime_per_sat_witness_seconds":float(np.mean([r["runtime_seconds"] for r in sat_rows])) if sat_rows else None,
                            "max_runtime_seconds":float(np.max([r["runtime_seconds"] for r in solver_rows])) if solver_rows else None,
                            "timeout_ms_per_instance":timeout_ms,"resource_limit_per_instance":rlimit,
                            "rows":solver_rows,
                            "interpretation":"SAT means a feasible state/error witness only. Timeouts are unresolved, not evidence of security."},
                        "scope":"Single-release unrestricted bounded-error modular feasibility is separate from closed-world candidate identification."}
                elif key=="repeated":
                    value=repeated_release_attack(protected,x_repeated,y_repeated,device,cfg["release_counts"],cfg["seed"],max_samples=min(128,len(x_repeated)),bootstrap_replicates=cfg["bootstrap_replicates"])
                elif key=="reconstruction":
                    value=reconstruction_attacks(protected,train_ds,test_ds,device,cfg,out)
                elif key=="utility":
                    base=_accuracy(baseline_out["logits"],baseline_out["labels"],cfg["seed"],cfg["bootstrap_replicates"])
                    prot=_accuracy(observed["logits"],observed["labels"],cfg["seed"]+1,cfg["bootstrap_replicates"])
                    multi=_protected_multi_release_utility(protected,test_loader,device,10,cfg["seed"]+500, cfg["bootstrap_replicates"])
                    value={"status":"PASS","n_test_samples":n,"unprotected_resnet18":{k:v for k,v in base.items() if k!="predictions"},
                        "protected_mlpo_t2_single_release":{k:v for k,v in prot.items() if k!="predictions"},
                        "protected_mlpo_t2_ten_release":multi,
                        "accuracy_difference_protected_minus_unprotected":prot["accuracy"]-base["accuracy"],
                        "historical_reported_values":{"baseline_test_accuracy":0.951,"t2_mean_single_release_test_accuracy":0.86735,"t2_majority_vote_accuracy":0.8673,"t2_probability_averaging_accuracy":0.8670},
                        "historical_values_note":"User-supplied research brief values; not treated as re-verified measurements. Actual run here evaluates the configured checkpoints on up to max_eval_samples official test examples.",
                        "existing_evaluation_records":{"baseline":_read_existing_record(cfg["baseline_evaluation"]),"t2_inference_comparison":_read_existing_record(cfg["t2_evaluation"])},
                        "global_multirelease_archive":hashes["global_multirelease_checkpoint_audit"]}
                elif key=="efficiency":
                    value=run_efficiency(baseline,protected,test_ds,device,cfg)
                else: continue
                value.setdefault("status","PASS")
                value["checkpoint_hashes"]={k:v for k,v in hashes.items() if "sha256" in k}
                results[key]=_write_result(out,file,value,chash)
            except Exception as exc:
                results[key]=_write_result(out,file,{"status":"FAIL","error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()},chash)
        return results
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"
        for key,file in EXPERIMENT_FILES.items():
            if key in ("correctness","attribute","statistics") or _read_completed(out,file,chash,resume) is not None: continue
            results[key]=_write_result(out,file,_blocked(reason),chash)
        return results

def _generate_reports(out,cfg,chash,resume):
    statuses={}
    for key,file in EXPERIMENT_FILES.items():
        p=out/file
        if p.exists():
            try: statuses[key]=load_json(p).get("status","NOT_RUN")
            except Exception: statuses[key]="FAIL"
        else: statuses[key]="NOT_RUN"
    statuses["attribute"]=statuses.get("attribute","BLOCKED")
    statuses["statistics"]="PASS"
    statuses["theoretical_bounded_error_uniqueness"]="BLOCKED"
    state_path=out/"state_recovery.json"
    solver_result={}
    if state_path.is_file():
        try: solver_result=load_json(state_path).get("solver_based_single_release_recovery",{})
        except Exception: solver_result={}
    solver_raw=solver_result.get("status","NOT_RUN")
    statuses["solver_based_single_release_recovery"]=solver_raw if solver_raw in ("PASS","PARTIAL","BLOCKED","NOT_RUN") else "BLOCKED"
    status_payload={"status":"PASS" if all(v in ("PASS","PARTIAL","BLOCKED","NOT_RUN") for v in statuses.values()) else "FAIL",
        "experiments":statuses,"note":"PASS means the implementation ran and produced a result; PARTIAL means bounded execution left unresolved instances; BLOCKED means prerequisites or formal methodology are missing; NOT_RUN means not executed."}
    status_path=out/"experiment_status.json"
    if not status_path.exists(): write_json_new(status_path,{"configuration_sha256":chash,**status_payload})
    def obj(name):
        p=out/name
        return load_json(p) if p.is_file() else {}
    cand=obj("candidate_recovery.json"); state=obj("state_recovery.json"); repeated=obj("repeated_release.json")
    utility=obj("utility_comparison.json"); recon=obj("reconstruction.json"); eff=obj("efficiency.json")
    observed={}
    if utility.get("status")=="PASS":
        observed["utility"]={
            "unprotected_test_accuracy":utility.get("unprotected_resnet18",{}).get("accuracy"),
            "unprotected_accuracy_ci":utility.get("unprotected_resnet18",{}).get("ci"),
            "protected_single_release_accuracy":utility.get("protected_mlpo_t2_single_release",{}).get("accuracy"),
            "protected_single_release_ci":utility.get("protected_mlpo_t2_single_release",{}).get("ci"),
            "protected_ten_release":utility.get("protected_mlpo_t2_ten_release")}
    if cand.get("status")=="PASS":
        observed["candidate_testing"]=[{"candidate_set_size":r.get("candidate_set_size"),"top1":r.get("top1_identification"),"top1_ci":r.get("top1_ci"),
            "topk":r.get("topk_identification"),"chance_top1":r.get("chance_top1"),
            "class_baseline_top1":r.get("class_baseline_top1"),"class_baseline_top1_ci":r.get("class_baseline_top1_ci"),
            "class_baseline_status":r.get("class_baseline_status"),
            "mean_bounded_error_compatible_candidates":r.get("mean_bounded_error_compatible_candidates")} for r in cand.get("candidate_results",[])]
    if state.get("status")=="PASS":
        observed["solver_based_single_release"] = state.get("solver_based_single_release_recovery",{})
        observed["candidate_restricted_state"] = state.get("candidate_restricted_attack",{})
    if repeated.get("status")=="PASS":
        observed["repeated_release"]=[{"release_count":r.get("release_count"),"projection_coordinate_accuracy":r.get("projection_coordinate_accuracy"),
            "projection_coordinate_ci":r.get("projection_coordinate_accuracy_ci"),"exact_projection_recovery":r.get("exact_noiseless_projection_recovery"),
            "exact_projection_ci":r.get("exact_projection_ci"),"quantized_state_coordinate_accuracy":r.get("quantized_state_coordinate_accuracy"),
            "exact_quantized_state_recovery":r.get("exact_quantized_state_recovery"),"exact_state_ci":r.get("exact_state_ci")} for r in repeated.get("results",[])]
    if recon.get("status")=="PASS":
        observed["reconstruction"]={k:{metric:v.get(metric) for metric in ("mse","mse_ci","psnr_db","psnr_ci","ssim","ssim_ci","ssim_global_approx","n","n_attacker_initializations")}
            for k,v in recon.get("methods",{}).items()}
        observed["reconstruction_paired_differences"]=recon.get("paired_differences_protected_minus_unprotected",{})
    if eff.get("status")=="PASS":
        observed["efficiency"]={"timings":{k:{"mean_ms":v.get("mean_ms"),"p95_ms":v.get("p95_ms")} for k,v in eff.get("timings",{}).items()},
            "throughput_samples_per_second":eff.get("throughput_samples_per_second"),"peak_gpu_memory_bytes":eff.get("peak_gpu_memory_bytes")}
    # Plot only observed measurements; missing experiments simply produce no plot.
    plot_dir=out/"plots"; plot_dir.mkdir(exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cand_rows=(cand.get("candidate_results") or []) if cand.get("status")=="PASS" else []
        rep_rows=(repeated.get("results") or []) if repeated.get("status")=="PASS" else []
        recon_rows=(recon.get("methods") or {}) if recon.get("status")=="PASS" else {}
        if cand_rows:
            target=plot_dir/"candidate_recovery_vs_set_size.png"
            if not target.exists():
                fig,ax=plt.subplots()
                ax.plot([r["candidate_set_size"] for r in cand_rows],[r["top1_identification"] for r in cand_rows],marker="o",label="Observed top-1")
                ax.plot([r["candidate_set_size"] for r in cand_rows],[r["chance_top1"] for r in cand_rows],linestyle="--",label="Chance")
                ax.set(xlabel="Candidate-set size",ylabel="Target identification rate",ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(target,dpi=150); plt.close(fig)
        if rep_rows:
            target=plot_dir/"repeated_release_recovery.png"
            if not target.exists():
                fig,ax=plt.subplots(); counts=[r["release_count"] for r in rep_rows]
                ax.plot(counts,[r["projection_coordinate_accuracy"] for r in rep_rows],marker="o",label="Projection coordinate")
                if all(r.get("exact_quantized_state_recovery") is not None for r in rep_rows):
                    ax.plot(counts,[r["exact_quantized_state_recovery"] for r in rep_rows],marker="s",label="Exact state")
                ax.set(xlabel="Independent releases of same state",ylabel="Recovery accuracy",ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(target,dpi=150); plt.close(fig)
        if recon_rows:
            target=plot_dir/"reconstruction_comparison.png"
            if not target.exists():
                names=list(recon_rows); fig,ax=plt.subplots(); ax.bar(range(len(names)),[recon_rows[n].get("mse",float("nan")) for n in names])
                ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace("_","\\n") for n in names],rotation=20,ha="right")
                ax.set(ylabel="Reconstruction MSE (lower is better)"); fig.tight_layout(); fig.savefig(target,dpi=150); plt.close(fig)
        if cand_rows and utility.get("status")=="PASS":
            target=plot_dir/"utility_protection_tradeoff.png"
            if not target.exists():
                acc=utility.get("protected_mlpo_t2_single_release",{}).get("accuracy")
                if acc is not None:
                    fig,ax=plt.subplots(); ax.plot([r["top1_identification"] for r in cand_rows],[acc]*len(cand_rows),marker="o")
                    for r in cand_rows: ax.annotate(f"N={r['candidate_set_size']}",(r["top1_identification"],acc))
                    ax.set(xlabel="Candidate attack top-1 identification",ylabel="Protected task accuracy",ylim=(0,1)); fig.tight_layout(); fig.savefig(target,dpi=150); plt.close(fig)
    except Exception as exc:
        # Plotting is supplemental; raw machine-readable experiment outputs remain authoritative.
        plot_error=out/"plot_generation_error.txt"
        if not plot_error.exists():
            with plot_error.open("x",encoding="utf-8",newline="\\n") as f: f.write(f"{type(exc).__name__}: {exc}\\n")
    stat_path=out/"statistical_summary.json"
    if not stat_path.exists():
        summary={"status":"PASS","experiment_statuses":statuses,
            "bounded_error_sufficient_condition_arithmetic":evaluate_bounded_error_sufficient_condition(q=17,B=2,m=64,k=64,eta=0.0),
            "confidence_interval_method":"Percentile bootstrap over independent examples where per-example observations are available; noisy releases are nested within input and not counted as independent model seeds.",
            "bootstrap_replicates":cfg["bootstrap_replicates"],"seed":cfg["seed"],
            "candidate_set_chance_levels":{str(n):1/n for n in cfg["candidate_sizes"]},
            "release_counts_are_repeated_observations_not_independent_training_seeds":True,
            "observed_metrics":observed,
            "limitations":["No model-training-seed generalization claim is supported by this single seed.","Bounded-error uniqueness proposition unavailable in repository source.","Sensitive-attribute dataset/model unavailable unless configured."]}
        write_json_new(stat_path,{"configuration_sha256":chash,**summary})
    research=["# MLPO-v4 security validation report","",
        f"- Configuration SHA-256: `{chash}`",f"- Device requested: `{cfg['device']}`",
        "- The protected classifier was not retrained or modified.","","## Experiment status",""]
    for key,val in statuses.items(): research.append(f"- **{key}: {val}**")
    research += ["","## Measured results"]
    if observed.get("utility"):
        u=observed["utility"]
        research.append(f"- Unprotected ResNet-18 accuracy on the evaluated subset: {u['unprotected_test_accuracy']}; 95% bootstrap CI: {u['unprotected_accuracy_ci']}.")
        research.append(f"- Protected T2 single-release accuracy on the same subset: {u['protected_single_release_accuracy']}; 95% bootstrap CI: {u['protected_single_release_ci']}.")
        multi=u.get("protected_ten_release") or {}
        if multi: research.append(f"- Protected T2 ten-release majority-vote accuracy: {multi.get('majority_vote_accuracy')}; probability-averaging accuracy: {multi.get('probability_averaging_accuracy')}.")
    if observed.get("candidate_testing"):
        research.append("- Public-model candidate testing (true target inserted into each candidate set):")
        for r in observed["candidate_testing"]: research.append(f"  - N={r['candidate_set_size']}: likelihood top-1={r['top1']}, random chance={r['chance_top1']}, public-class baseline top-1={r.get('class_baseline_top1')}, bounded-error-compatible candidates (mean)={r['mean_bounded_error_compatible_candidates']}.")
    if observed.get("repeated_release"):
        research.append("- Repeated-release maximum-likelihood estimator:")
        for r in observed["repeated_release"]: research.append(f"  - Releases={r['release_count']}: projection coordinate accuracy={r['projection_coordinate_accuracy']}, exact projection recovery={r['exact_projection_recovery']}, exact state recovery={r['exact_quantized_state_recovery']}.")
    if observed.get("solver_based_single_release"):
        solver_summary=observed["solver_based_single_release"]
        research.append("- Single-release bounded solver: status={0}, attempted={1}, SAT witnesses={2}, UNSAT={3}, timeout/unknown={4}, exact state recoveries={5}.".format(solver_summary.get("status"),solver_summary.get("n_attempted"),solver_summary.get("n_sat_feasible_witnesses"),solver_summary.get("n_unsat"),solver_summary.get("n_timeouts_or_unknown"),solver_summary.get("n_exact_state_recoveries")))
        research.append("- SAT is only a feasible witness; timeout/unknown is unresolved and is not evidence of security.")
    if observed.get("reconstruction"):
        research.append("- Reconstruction metrics (MSE, PSNR, standard local-window SSIM, and the separately labeled global SSIM approximation) are in `reconstruction.json` and the statistical summary; test samples were not used for attacker training.")
    if observed.get("reconstruction_paired_differences"):
        for metric,detail in observed["reconstruction_paired_differences"].items():
            research.append("- Paired protected-minus-unprotected {0} difference: mean={1}, 95% bootstrap CI={2}.".format(metric,detail.get("protected_minus_unprotected_mean"),detail.get("ci")))
    if observed.get("efficiency"): research.append("- Component latency, throughput, and storage measurements are in `efficiency.json`.")
    theorem_eval=evaluate_bounded_error_sufficient_condition(q=17,B=2,m=64,k=64,eta=0.0)
    research += ["","## Mathematical condition audit",
        f"- For q=17, B=2, m=k=64 and eta=0, the supplied expression gives LHS={theorem_eval['lhs']:.6f} and RHS={theorem_eval['rhs']:.6f}; it is **not satisfied**.",
        "- For nonnegative eta, the RHS only increases. This does not prove uniqueness impossible.",
        "- The inequality's derivation, direction, and assumptions remain unverified because the originating theorem and its full assumptions are not identified in the repository.",
        "","## Interpretation limits",
        "- Candidate identification is a closed-world experiment with a target inserted into the gallery; it is not generic exact-state inversion.",
        "- Repeated-release results use independent noise draws for the same input state; releases are not independent model-training seeds.",
        "- Sensitive-attribute inference remains blocked unless genuine documented attribute labels, reviewed use terms, and a compatible target model are supplied.",
        "- Solver SAT means a feasible witness, not uniqueness; timeout/unknown is unresolved, not evidence of security.",
        "- The global multi-release checkpoint is used only if its association with the archived summary is verified.",
        "- Brief-supplied historical values are context, not re-verified results in this run.",""]
    research_path=out/"research_summary.md"
    if not research_path.exists():
        with research_path.open("x",encoding="utf-8",newline="\n") as f: f.write("\n".join(research)+"\n")
    def tex_escape(value): return str(value).replace("_",r"\_").replace("%",r"\%")
    tex=[r"% Generated from machine-readable security validation results.",r"\begin{table*}[t]",r"\centering",
         r"\caption{MLPO-v4 security validation status and measured results}",r"\begin{tabular}{lll}",r"\hline",
         r"Experiment & Metric & Value \\",r"\hline"]
    for key,val in statuses.items(): tex.append(f"{tex_escape(key)} & status & {tex_escape(val)} " + r"\\")
    if observed.get("utility"):
        u=observed["utility"]
        tex.append("Utility & unprotected accuracy & "+tex_escape(u["unprotected_test_accuracy"])+" "+r"\\")
        tex.append("Utility & protected T2 single-release accuracy & "+tex_escape(u["protected_single_release_accuracy"])+" "+r"\\")
        multi=u.get("protected_ten_release") or {}
        if multi:
            tex.append("Utility & T2 majority vote (10 releases) & "+tex_escape(multi.get("majority_vote_accuracy"))+" "+r"\\")
            tex.append("Utility & T2 probability averaging (10 releases) & "+tex_escape(multi.get("probability_averaging_accuracy"))+" "+r"\\")
    for r in observed.get("candidate_testing",[]):
        tex.append(f"Candidate attack N={r['candidate_set_size']} & top-1 / chance & {tex_escape(r['top1'])} / {tex_escape(r['chance_top1'])} "+r"\\")
    for r in observed.get("candidate_testing",[]):
        tex.append("Candidate class baseline N={0} & top-1 & {1} ".format(r["candidate_set_size"],tex_escape(r.get("class_baseline_top1")))+r"\\")
    if observed.get("solver_based_single_release"):
        s=observed["solver_based_single_release"]
        tex.append("Single-release solver & SAT / timeout / exact recovery & {0} / {1} / {2} ".format(tex_escape(s.get("n_sat_feasible_witnesses")),tex_escape(s.get("n_timeouts_or_unknown")),tex_escape(s.get("n_exact_state_recoveries")))+r"\\")
    theorem_eval=evaluate_bounded_error_sufficient_condition(q=17,B=2,m=64,k=64,eta=0.0)
    tex.append("Bounded-error condition & LHS / RHS & {0:.6f} / {1:.6f} ".format(theorem_eval["lhs"],theorem_eval["rhs"])+r"\\")
    tex.append("Bounded-error condition & satisfied & {0} ".format(tex_escape(theorem_eval["status"]))+r"\\")
    for r in observed.get("repeated_release",[]):
        tex.append(f"Repeated release N={r['release_count']} & exact projection / exact state & {tex_escape(r['exact_projection_recovery'])} / {tex_escape(r['exact_quantized_state_recovery'])} "+r"\\")
    for name,metrics in observed.get("reconstruction",{}).items():
        tex.append(f"{tex_escape(name)} & MSE / PSNR dB / SSIM approx. & {tex_escape(metrics.get('mse'))} / {tex_escape(metrics.get('psnr_db'))} / {tex_escape(metrics.get('ssim'))} "+r"\\")
    for name,timing in (observed.get("efficiency",{}).get("timings") or {}).items():
        tex.append(f"{tex_escape(name)} & mean / p95 latency ms & {tex_escape(timing.get('mean_ms'))} / {tex_escape(timing.get('p95_ms'))} "+r"\\")
    tex += [r"\hline",r"\end{tabular}",r"\end{table*}"]
    tex_path=out/"ieee_results_tables.tex"
    if not tex_path.exists():
        with tex_path.open("x",encoding="utf-8",newline="\n") as f: f.write("\n".join(tex)+"\n")
    for file in REQUIRED_OUTPUTS:
        p=out/file
        if p.exists(): continue
        if file.endswith(".json"):
            write_json_new(p,{"configuration_sha256":chash,"status":"NOT_RUN","reason":"No experiment result was produced in this invocation."})
        elif file.endswith(".md"):
            with p.open("x",encoding="utf-8",newline="\n") as f: f.write("# Not run\n\nNo experiment result was produced.\n")
        elif file.endswith(".tex"):
            with p.open("x",encoding="utf-8",newline="\n") as f: f.write("% No measured table available.\n")

def run(args):
    cfg=dict(DEFAULTS)
    if args.config:
        supplied=json.loads(Path(args.config).read_text(encoding="utf-8")); cfg.update(supplied)
    cfg["device"]=args.device
    if args.max_eval_samples is not None: cfg["max_eval_samples"]=args.max_eval_samples
    if args.decoder_epochs is not None: cfg["decoder_epochs"]=args.decoder_epochs
    if args.download_data: cfg["download_data"]=True
    chash=config_hash(cfg)
    out=latest_output_dir(args.output_root) if args.resume else make_output_dir(args.output_root)
    if args.resume:
        manifest_path=out/"run_state.json"
        if not manifest_path.is_file(): raise RuntimeError(f"Resume directory lacks run_state.json: {out}")
        manifest=load_json(manifest_path)
        if manifest.get("configuration_sha256")!=chash: raise RuntimeError("Resume configuration hash differs from existing run state; refusing to mix runs.")
    else:
        manifest={"status":"RUNNING","configuration_sha256":chash,"configuration":cfg,"environment":environment_manifest(),"output_dir":str(out),
            "checkpoint_provenance":{},"outputs":{},"training_policy":"No Stage A/B1/B2/C classifier training is launched."}
        write_json_new(out/"run_state.json",manifest)
        write_json_new(out/"configuration.json",{"status":"PASS","configuration_sha256":chash,"configuration":cfg})
    # Correctness and explicitly blocked attribute module do not require checkpoints.
    completed=_read_completed(out,"correctness_tests.json",chash,args.resume)
    if completed is None:
        corr=run_correctness_tests(cfg["seed"])
        corr["status"]="PASS" if corr["status"]=="PASS" else "FAIL"
        _write_result(out,"correctness_tests.json",corr,chash)
    completed=_read_completed(out,"attribute_inference.json",chash,args.resume)
    if completed is None: _write_result(out,"attribute_inference.json",run_attribute_inference(cfg,torch.device(args.device)),chash)
    # Every available experiment is attempted; missing local artifacts are reported BLOCKED.
    _run_model_experiments(out,cfg,chash,torch.device(args.device),args.resume)
    _generate_reports(out,cfg,chash,args.resume)
    manifest=load_json(out/"run_state.json")
    result_statuses=[load_json(out/f).get("status","NOT_RUN") for f in EXPERIMENT_FILES.values() if (out/f).is_file()]
    manifest["status"]="FAILED" if "FAIL" in result_statuses else ("COMPLETE_WITH_BLOCKERS" if "BLOCKED" in result_statuses else "COMPLETE")
    manifest["finished_at"]=time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["experiment_status"]=load_json(out/"experiment_status.json")["experiments"]
    manifest["checkpoint_provenance"]={}
    for result_file in ("candidate_recovery.json","state_recovery.json","reconstruction.json","repeated_release.json","utility_comparison.json","efficiency.json"):
        result_path=out/result_file
        if result_path.is_file():
            result_obj=load_json(result_path)
            if result_obj.get("checkpoint_hashes"): manifest["checkpoint_provenance"].update(result_obj["checkpoint_hashes"])
            if result_obj.get("global_multirelease_archive") is not None:
                manifest["checkpoint_provenance"]["global_multirelease_checkpoint_audit"]=result_obj["global_multirelease_archive"]
            if result_obj.get("existing_evaluation_records") is not None:
                manifest["evaluation_record_provenance"]=result_obj["existing_evaluation_records"]
            if result_obj.get("status")=="BLOCKED": manifest["checkpoint_provenance"].setdefault("model_artifacts_status","BLOCKED: "+result_obj.get("reason","prerequisite missing"))
    manifest["outputs"]={str(p.relative_to(out)):sha256_file(p) for p in out.rglob("*") if p.is_file() and p.name not in ("manifest.json","manifest_resume_final.json")}
    if not (out/"manifest.json").exists(): write_json_new(out/"manifest.json",manifest)
    else:
        # Resume never overwrites a completed manifest; append a new immutable audit record.
        if not (out/"manifest_resume_final.json").exists(): write_json_new(out/"manifest_resume_final.json",manifest)
    print(json.dumps({"output_dir":str(out),"status":manifest["status"],"configuration_sha256":chash,"experiment_status":load_json(out/"experiment_status.json")["experiments"]},indent=2))
    failed=any(load_json(out/f).get("status")=="FAIL" for f in EXPERIMENT_FILES.values() if (out/f).is_file())
    return 0 if load_json(out/"correctness_tests.json").get("status")=="PASS" and not failed else 2

def smoke(args):
    cfg=dict(DEFAULTS); cfg["device"]="cpu"; chash=config_hash(cfg); out=make_output_dir(args.output_root)
    manifest={"status":"SMOKE_TEST","configuration_sha256":chash,"configuration":cfg,"environment":environment_manifest(),"output_dir":str(out),"training_policy":"No classifier training."}
    write_json_new(out/"manifest.json",manifest); write_json_new(out/"configuration.json",{"status":"PASS","configuration_sha256":chash,"configuration":cfg})
    corr=run_correctness_tests(cfg["seed"],noise_draws=5000); _write_result(out,"correctness_tests.json",corr,chash)
    _write_result(out,"attribute_inference.json",attribute_inference_status(cfg),chash)
    for key,file in EXPERIMENT_FILES.items():
        if file in ("correctness_tests.json","attribute_inference.json","statistical_summary.json"): continue
        _write_result(out,file,{"status":"NOT_RUN","reason":"--smoke-test performs CPU correctness checks only; no checkpoint/data experiment was run."},chash)
    _generate_reports(out,cfg,chash,False)
    print(json.dumps({"output_dir":str(out),"smoke_test_status":corr["status"],"n_tests":corr["n_tests"],"n_pass":corr["n_pass"],"n_fail":corr["n_fail"]},indent=2))
    return 0 if corr["status"]=="PASS" else 2

def build_parser():
    p=argparse.ArgumentParser(description="MLPO-v4 security validation without classifier retraining")
    mode=p.add_mutually_exclusive_group(required=True); mode.add_argument("--smoke-test",action="store_true"); mode.add_argument("--run",action="store_true"); mode.add_argument("--resume",action="store_true")
    p.add_argument("--device",default="cuda",help="cuda or cpu; no silent fallback")
    p.add_argument("--config",help="Optional JSON configuration merged over documented defaults")
    p.add_argument("--output-root",default="results_security_validation")
    p.add_argument("--max-eval-samples",type=int); p.add_argument("--decoder-epochs",type=int)
    p.add_argument("--download-data",action="store_true",help="Explicitly allow CIFAR-10 download if missing")
    return p

def main(argv=None):
    args=build_parser().parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available() and not args.smoke_test:
        print("ERROR: CUDA was requested but is unavailable; refusing silent CPU fallback.",file=sys.stderr); return 2
    try: return smoke(args) if args.smoke_test else run(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}",file=sys.stderr); return 2
