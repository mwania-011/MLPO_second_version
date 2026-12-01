"""Concrete candidate, repeated-release, and image-reconstruction attacks."""
from __future__ import annotations
import math, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from .metrics import bootstrap_mean_ci, image_metrics
from .models import collect_candidate_states

def _center(x,q=17): return torch.remainder(x+q//2,q)-q//2

def _log_noise_prob(error, operator):
    # Exact support/probabilities are taken from the repository's operator buffers.
    vals=operator.noise_values.detach().cpu().long(); probs=operator.noise_probs.detach().cpu().double()
    out=torch.full(error.shape, -torch.inf, dtype=torch.float64)
    for v,p in zip(vals.tolist(),probs.tolist()):
        out[error.cpu()==v]=math.log(p)
    return out

def candidate_testing(model, observed, candidate_states, candidate_u, candidate_labels, sizes=(2,5,10,20,50), top_k=(1,3,5), seed=20261017, max_targets=256, target_candidate_states=None, target_candidate_u=None, target_public_classes=None, candidate_public_classes=None):
    """Known-target-in-candidate-set public-model likelihood ranking, not general state inversion."""
    start=time.perf_counter(); rng=np.random.default_rng(seed)
    n=min(len(observed["z"]),max_targets); q=int(model.operator.q)
    z=torch.round(observed["z"][:n]*q).long(); y=torch.remainder(z,q)
    # Never construct attacker candidates from ground-truth fields in observed.
    # Closed-world targets must be separately passed as public candidate inputs processed
    # by the public model, just like the decoy gallery.
    if target_candidate_u is None or target_candidate_states is None:
        return {"status":"BLOCKED","implementation_status":"BLOCKED",
            "reason":"Explicit public target-candidate states/projections are required; observed ground-truth state/projection fields are not accepted as gallery inputs."}
    target_u=target_candidate_u.detach().cpu().long()[:n]
    target_states=target_candidate_states.detach().cpu().long()[:n]
    if len(target_u)<n or len(target_states)<n:
        raise ValueError("Target candidate gallery arrays do not cover all evaluated targets")
    cand_u=candidate_u.detach().cpu().long(); cand_states=candidate_states.detach().cpu().long(); cand_labels=candidate_labels.detach().cpu().long()
    # Reuse candidate pool indices across targets; target candidate is always included and is the only known identity.
    results=[]
    for size in sizes:
        if size<1: continue
        ranks=[]; state_hits=[]; compatible_counts=[]; true_compatible=[]; tie_counts=[]; target_impossible=[]; class_ranks=[]; class_hits=[]
        for i in range(n):
            available=np.arange(len(cand_u))
            if len(available)<size-1: continue
            decoys=rng.choice(available,size=size-1,replace=False) if size>1 else np.empty(0,dtype=int)
            us=torch.cat([target_u[i:i+1],cand_u[torch.as_tensor(decoys,dtype=torch.long)]],dim=0)
            states=torch.cat([target_states[i:i+1],cand_states[torch.as_tensor(decoys,dtype=torch.long)]],dim=0)
            # Score candidate likelihood P(y | A s), with exact centered modular error convention.
            err=_center(y[i].unsqueeze(0)-us,q)
            logp=_log_noise_prob(err,model.operator)
            scores=logp.sum(dim=1)
            compatible=torch.isfinite(scores)
            compatible_counts.append(int(compatible.sum()))
            true_compatible.append(int(bool(compatible[0])))
            target_impossible.append(int(not bool(compatible[0])))
            tie_counts.append(int((scores == scores.max()).sum()) if bool(torch.isfinite(scores.max())) else int(size))
            # Randomize tied likelihoods with the seeded gallery RNG; argsort's
            # implementation-dependent tie order must not favor target position 0.
            if not bool(torch.isfinite(scores[0])):
                rank=int(size)+1
                winner=None
            else:
                greater=int((scores > scores[0]).sum())
                tied=(scores == scores[0]).nonzero(as_tuple=False).flatten().cpu().numpy()
                tie_order=rng.permutation(tied)
                target_tie_position=int(np.flatnonzero(tie_order == 0)[0])+1 if 0 in tied else len(tied)+1
                rank=greater+target_tie_position
                best=float(scores.max())
                winners=(scores == best).nonzero(as_tuple=False).flatten().cpu().numpy()
                winner=int(rng.choice(winners))
            ranks.append(rank)
            state_hits.append(int(winner is not None and torch.equal(states[winner],target_states[i])))
            if target_public_classes is not None and candidate_public_classes is not None:
                target_public_class=int(torch.as_tensor(observed["logits"][i]).argmax().item())
                gallery_classes=torch.cat([torch.as_tensor(target_public_classes[i]).reshape(1).cpu().long(),
                    torch.as_tensor(candidate_public_classes).cpu().long()[torch.as_tensor(decoys,dtype=torch.long)]])
                class_scores=(gallery_classes==target_public_class).long()
                class_greater=int((class_scores>class_scores[0]).sum())
                class_tied=(class_scores==class_scores[0]).nonzero(as_tuple=False).flatten().cpu().numpy()
                class_tie_order=rng.permutation(class_tied)
                class_target_position=int(np.flatnonzero(class_tie_order==0)[0])+1
                class_ranks.append(class_greater+class_target_position)
                class_best=(class_scores==class_scores.max()).nonzero(as_tuple=False).flatten().cpu().numpy()
                class_winner=int(rng.choice(class_best))
                class_hits.append(int(class_winner==0))
        if not ranks: continue
        arr=np.asarray(ranks)
        results.append({"candidate_set_size":int(size),"n_targets":len(arr),"top1_identification":float((arr<=1).mean()),
            "top1_ci":bootstrap_mean_ci((arr<=1).astype(float),seed,1000),
            "topk_identification":{str(min(int(k),int(size))):float((arr<=min(int(k),int(size))).mean()) for k in top_k},
            "chance_top1":1.0/size,"random_guess_top1":1.0/size,"mean_true_candidate_rank":float(arr.mean()),
            "class_baseline_top1":float(np.mean(np.asarray(class_hits,dtype=float))) if len(class_hits)==len(arr) else None,
            "class_baseline_top1_ci":bootstrap_mean_ci(class_hits,seed+size,1000) if len(class_hits)==len(arr) else None,
            "class_baseline_mean_rank":float(np.mean(class_ranks)) if len(class_ranks)==len(arr) else None,
            "class_baseline_status":"PASS" if len(class_hits)==len(arr) else "BLOCKED",
            "exact_quantized_state_match_of_top_ranked_candidate":float(np.mean(state_hits)),
            "mean_bounded_error_compatible_candidates":float(np.mean(compatible_counts)),
            "mean_top_score_tie_count":float(np.mean(tie_counts)),
            "target_impossible_likelihood_rate":float(np.mean(target_impossible)),
            "true_candidate_bounded_error_compatibility_rate":float(np.mean(true_compatible)),
            "runtime_seconds":None})
    elapsed=time.perf_counter()-start
    for row in results: row["runtime_seconds"]=elapsed/max(1,len(results))
    any_success=any(row["top1_identification"]>row["chance_top1"] for row in results)
    return {"status":"PASS","implementation_status":"PASS","security_outcome":"IDENTIFICATION_ABOVE_CHANCE_OBSERVED" if any_success else "NO_ABOVE_CHANCE_RESULT_OBSERVED",
        "attack":"public-model candidate likelihood ranking","experiment_type":"CLOSED_WORLD_TARGET_INSERTED",
        "interpretation":"The target identity is explicitly inserted into each gallery; results measure closed-world candidate identification only and are not unrestricted exact-state recovery.",
        "n_targets":n,"candidate_results":results,"score":"sum-coordinate log likelihood under the exact bounded discrete noise distribution",
        "tie_policy":"Seeded random tie-breaking; impossible target likelihoods are assigned worst rank rather than receiving an arbitrary favorable argsort position.",
        "gallery_policy":"Each target receives an independently drawn decoy gallery without replacement within that gallery; official test targets and training-partition decoys are disjoint.",
        "seed":seed,"observed_ground_truth_used_for_gallery":False}

def modular_rank_and_inverse(matrix, q=17):
    """Gaussian elimination over prime field F_q; returns rank and inverse if full rank."""
    a=[[int(v)%q for v in row] for row in matrix.detach().cpu().tolist()]
    n=len(a)
    if any(len(row)!=n for row in a): return {"rank":None,"inverse":None}
    inv=[[int(i==j) for j in range(n)] for i in range(n)]
    rank=0
    for col in range(n):
        pivot=next((r for r in range(rank,n) if a[r][col]%q),None)
        if pivot is None: continue
        a[rank],a[pivot]=a[pivot],a[rank]; inv[rank],inv[pivot]=inv[pivot],inv[rank]
        factor=pow(a[rank][col],-1,q)
        a[rank]=[(v*factor)%q for v in a[rank]]; inv[rank]=[(v*factor)%q for v in inv[rank]]
        for r in range(n):
            if r==rank: continue
            f=a[r][col]%q
            if f:
                a[r]=[(a[r][c]-f*a[rank][c])%q for c in range(n)]
                inv[r]=[(inv[r][c]-f*inv[rank][c])%q for c in range(n)]
        rank+=1
        if rank==n: break
    return {"rank":rank,"inverse":torch.tensor(inv,dtype=torch.int64) if rank==n else None}

def repeated_release_mle(observations, operator):
    """Exact per-coordinate ML from releases only; no ground-truth state/projection input.

    observations has shape (releases, examples, coordinates) and contains residues mod q.
    A candidate gets -infinity likelihood if any residual is outside the operator's
    exact discrete noise support. Coordinates with no feasible candidate are marked -1.
    """
    obs=torch.as_tensor(observations,dtype=torch.int64).cpu()
    if obs.ndim != 3:
        raise ValueError("observations must have shape (releases, examples, coordinates)")
    q=int(operator.q)
    if obs.shape[0] < 1 or obs.shape[-1] < 1:
        raise ValueError("at least one release and one coordinate are required")
    scores=torch.full((obs.shape[1],obs.shape[2],q),-torch.inf,dtype=torch.float64)
    for cand in range(q):
        residual=_center(obs-cand,q)
        # A single impossible release makes the complete candidate likelihood zero.
        scores[:,:,cand]=_log_noise_prob(residual,operator).sum(dim=0)
    feasible=torch.isfinite(scores).any(dim=-1)
    estimates=scores.argmax(dim=-1)
    estimates=torch.where(feasible,estimates,torch.full_like(estimates,-1))
    return estimates, scores

def repeated_release_attack(model, inputs, labels, device, release_counts=(1,2,5,10,20,50,100), seed=20261017, max_samples=128, bootstrap_replicates=1000):
    """Evaluate repeated-release ML; ground truth is used only after estimation for scoring."""
    start=time.perf_counter(); model.eval(); q=int(model.operator.q)
    x=inputs[:max_samples].to(device)
    with torch.no_grad():
        h=model.adapter(model.encoder(x)); b=float(getattr(model,"adapter_bound",1.0)); t=float(getattr(model,"adapter_tanh_temperature",1.0))
        h=b*torch.tanh(h/(b*t)); state=torch.remainder(torch.floor(model.operator.gamma*h+0.5).long(),q).cpu()
        true_u=torch.remainder(state @ model.operator.A.T.cpu(),q)
        all_obs=[]
        for r in range(max(release_counts)):
            gen=torch.Generator(device="cpu").manual_seed(int(seed)+r*100003)
            z=model.operator(h,generator=gen).cpu()
            all_obs.append(torch.remainder(torch.round(z*q).long(),q))
    obs=torch.stack(all_obs) # releases x examples x coordinates
    rows=[]
    inv_info=modular_rank_and_inverse(model.operator.A.T.cpu(),q)
    for count in release_counts:
        current=obs[:count]
        # The estimator receives only public operator parameters and released observations.
        uhat, scores = repeated_release_mle(current, model.operator)
        if bool(torch.any(uhat < 0)):
            raise RuntimeError("Some coordinates have no candidate with nonzero likelihood; refusing arbitrary recovery.")
        coord=(uhat==true_u).float().mean(dim=1).numpy()
        exact_u=(uhat==true_u).all(dim=1).numpy().astype(float)
        state_exact=None; state_coord=None
        if inv_info["inverse"] is not None:
            # u = s @ A.T, so s = u @ inverse(A.T) over F_q.
            inv=inv_info["inverse"]
            shat=torch.remainder(uhat @ inv,q)
            state_coord=(shat==state).float().mean(dim=1).numpy()
            state_exact=(shat==state).all(dim=1).numpy().astype(float)
        rows.append({"release_count":int(count),"n_independent_inputs":len(x),
            "projection_coordinate_accuracy":float(coord.mean()),"projection_coordinate_accuracy_ci":bootstrap_mean_ci(coord,seed+count,bootstrap_replicates),
            "exact_noiseless_projection_recovery":float(exact_u.mean()),"exact_projection_ci":bootstrap_mean_ci(exact_u,seed+count+1,bootstrap_replicates),
            "quantized_state_coordinate_accuracy":float(state_coord.mean()) if state_coord is not None else None,
            "quantized_state_coordinate_accuracy_ci":bootstrap_mean_ci(state_coord,seed+count+3,bootstrap_replicates) if state_coord is not None else None,
            "exact_quantized_state_recovery":float(state_exact.mean()) if state_exact is not None else None,
            "exact_state_ci":bootstrap_mean_ci(state_exact,seed+count+2,bootstrap_replicates) if state_exact is not None else None})
    exact_state_observed=any((r.get("exact_quantized_state_recovery") or 0)>0 for r in rows)
    exact_projection_observed=any((r.get("exact_noiseless_projection_recovery") or 0)>0 for r in rows)
    return {"status":"PASS","implementation_status":"PASS",
        "security_outcome":"EXACT_STATE_RECOVERY_OBSERVED" if exact_state_observed else ("EXACT_PROJECTION_RECOVERY_OBSERVED" if exact_projection_observed else "NO_EXACT_RECOVERY_OBSERVED_IN_THIS_RUN"),
        "security_interpretation":"Any observed exact recovery is a vulnerability finding. Failure to observe exact recovery in this bounded sample is not evidence of resistance.",
        "attack":"coordinate-wise maximum-likelihood estimator over repeated independent releases",
        "n_inputs":len(x),"release_counts":list(map(int,release_counts)),"results":rows,
        "matrix_rank_over_F17":inv_info["rank"],"state_inversion_available":inv_info["inverse"] is not None,
        "theoretical_proposition_bound":{"status":"BLOCKED","reason":"The proposition and bound expression are not present in the checked repository source/configuration. No theoretical bound is invented."},
        "solver_based_single_release_attack":{"status":"BLOCKED","reason":"No bounded-error modular solver was integrated or verified; repeated-release ML estimator is implemented independently."},
        "runtime_seconds":time.perf_counter()-start,
        "independence_note":"The independent unit for confidence intervals is the input example; repeated releases of one input are not treated as independent samples."}

class ImageDecoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(input_dim,512),nn.ReLU(),nn.Linear(512,1024),nn.ReLU(),nn.Linear(1024,3072),nn.Sigmoid())
    def forward(self,x): return self.net(x).reshape(-1,3,32,32)

def _encode_batch(model, x, device, seed):
    with torch.no_grad():
        x=x.to(device); feat=model.encoder(x); h=model.adapter(feat)
        b=float(getattr(model,"adapter_bound",1.0)); t=float(getattr(model,"adapter_tanh_temperature",1.0))
        h=b*torch.tanh(h/(b*t))
        gen=torch.Generator(device="cpu").manual_seed(int(seed))
        z=model.operator(h,generator=gen)
        return feat.detach().cpu(),z.detach().cpu(),model.receiver(z).detach().cpu()

def _features_for_images(model, normalized, device, seed, batch=128):
    feat=[]; z=[]; logits=[]
    for start in range(0,len(normalized),batch):
        a,b,c=_encode_batch(model,normalized[start:start+batch],device,seed+start)
        feat.append(a); z.append(b); logits.append(c)
    return torch.cat(feat),torch.cat(z),torch.cat(logits)

def _train_decoder(train_x, train_y, val_x, val_y, test_x, test_y, device, epochs=3, batch_size=128, lr=.001, seed=20261017):
    torch.manual_seed(seed); net=ImageDecoder(train_x.shape[1]).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=lr); best=float("inf"); best_state=None; history=[]; start=time.perf_counter()
    loader=DataLoader(TensorDataset(train_x,train_y),batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    for epoch in range(epochs):
        net.train(); losses=[]
        for a,b in loader:
            a=a.to(device); b=b.to(device); opt.zero_grad(set_to_none=True); pred=net(a); loss=((pred-b)**2).mean(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad(): v=float(((net(val_x.to(device))-val_y.to(device))**2).mean())
        history.append({"epoch":epoch+1,"train_mse":float(np.mean(losses)),"validation_mse":v})
        if v<best: best=v; best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    if best_state is not None: net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad(): pred=net(test_x.to(device)).cpu()
    return pred,{"architecture":"MLP 512-1024-3072 with ReLU/Sigmoid","epochs":epochs,"optimizer":"Adam","learning_rate":lr,"batch_size":batch_size,"best_validation_mse":best,"history":history,"training_seconds":time.perf_counter()-start}

def reconstruction_attacks(model, train_dataset, test_dataset, device, cfg, output_dir):
    """Auxiliary-example nearest-neighbor and learned decoder attacks; test images never train the decoder."""
    rng=np.random.default_rng(int(cfg["seed"]))
    ntr=min(int(cfg["reconstruction_train_samples"]),len(train_dataset)); nv=min(int(cfg["reconstruction_val_samples"]),max(0,len(train_dataset)-ntr)); nte=min(int(cfg["reconstruction_test_samples"]),len(test_dataset))
    order=rng.permutation(len(train_dataset)); tri=order[:ntr]; vai=order[ntr:ntr+nv]; tei=np.arange(nte)
    def norm_images(ds,idx):
        return torch.stack([ds[int(i)][0] for i in idx])
    xtr=norm_images(train_dataset,tri); xva=norm_images(train_dataset,vai); xte=norm_images(test_dataset,tei)
    rawtr=torch.as_tensor(train_dataset.data[tri].copy()).permute(0,3,1,2).float()/255
    rawva=torch.as_tensor(train_dataset.data[vai].copy()).permute(0,3,1,2).float()/255
    rawte=torch.as_tensor(test_dataset.data[tei].copy()).permute(0,3,1,2).float()/255
    ftr,ztr,ltr=_features_for_images(model,xtr,device,cfg["seed"])
    fva,zva,lva=_features_for_images(model,xva,device,cfg["seed"]+1)
    fte,zte,lte=_features_for_images(model,xte,device,cfg["seed"]+2)
    out={"status":"PASS","implementation_status":"PASS",
        "security_outcome":"MEASURED_RECONSTRUCTION_QUALITY_NO_AUTOMATIC_PROTECTION_CLAIM",
        "n_attacker_train":ntr,"n_attacker_validation":nv,"n_evaluation":nte,
        "split_policy":"CIFAR-10 training partition for attacker training/validation; official test images used only for evaluation; disjoint indices.",
        "normalization":"Decoder targets and metrics use raw RGB values scaled to [0,1]; model inputs use the repository CIFAR-10 normalization.",
        "methods":{}}
    # Candidate retrieval in feature space with nearest squared Euclidean distance.
    for name,bank,target in (("unprotected_encoder_nearest_neighbor",ftr,fte),("protected_single_release_nearest_neighbor",ztr,zte)):
        dist=torch.cdist(target.float(),bank.float()); nearest=dist.argmin(1); pred=rawtr[nearest]
        m=image_metrics(rawte,pred)
        out["methods"][name]={"mse":float(m["mse"].mean()),"mse_ci":bootstrap_mean_ci(m["mse"],cfg["seed"],cfg["bootstrap_replicates"]),"psnr_db":float(m["psnr"].mean()),"psnr_ci":bootstrap_mean_ci(m["psnr"],cfg["seed"]+1,cfg["bootstrap_replicates"]),"ssim":float(m["ssim"].mean()),"ssim_ci":bootstrap_mean_ci(m["ssim"],cfg["seed"]+2,cfg["bootstrap_replicates"]),"ssim_global_approx":float(m["ssim_global_approx"].mean()),"n":nte,
            "description":"Nearest auxiliary training image in representation Euclidean space."}
    # Task-output-only candidate retrieval: same predicted class, nearest image by deterministic order.
    train_pred=ltr.argmax(1); test_pred=lte.argmax(1); outimgs=[]
    for i,cls in enumerate(test_pred):
        matches=(train_pred==cls).nonzero(as_tuple=False).flatten()
        outimgs.append(rawtr[int(matches[0])] if len(matches) else rawtr[0])
    task_pred=torch.stack(outimgs); tm=image_metrics(rawte,task_pred)
    out["methods"]["task_output_only_retrieval"]={"mse":float(tm["mse"].mean()),"mse_ci":bootstrap_mean_ci(tm["mse"],cfg["seed"],cfg["bootstrap_replicates"]),"psnr_db":float(tm["psnr"].mean()),"psnr_ci":bootstrap_mean_ci(tm["psnr"],cfg["seed"]+1,cfg["bootstrap_replicates"]),"ssim":float(tm["ssim"].mean()),"ssim_ci":bootstrap_mean_ci(tm["ssim"],cfg["seed"]+2,cfg["bootstrap_replicates"]),"ssim_global_approx":float(tm["ssim_global_approx"].mean()),"n":nte,
        "description":"Returns first auxiliary training image whose public task model predicts the same class; a deliberately limited task-output-only baseline."}
    decoder_specs={}
    for name,tr,va,te in (("unprotected_encoder_decoder",ftr,fva,fte),("protected_single_release_decoder",ztr,zva,zte)):
        runs=[]
        for attacker_seed in cfg.get("decoder_seeds",[cfg["seed"]]):
            pred,meta=_train_decoder(tr,rawtr,va,rawva,te,rawte,device,epochs=int(cfg["decoder_epochs"]),batch_size=int(cfg["decoder_batch_size"]),lr=float(cfg["decoder_lr"]),seed=int(attacker_seed))
            m=image_metrics(rawte,pred)
            meta.update({"attacker_seed":int(attacker_seed),"mse":float(m["mse"].mean()),"mse_ci":bootstrap_mean_ci(m["mse"],cfg["seed"],cfg["bootstrap_replicates"]),
                "psnr_db":float(m["psnr"].mean()),"psnr_ci":bootstrap_mean_ci(m["psnr"],cfg["seed"]+1,cfg["bootstrap_replicates"]),
                "ssim":float(m["ssim"].mean()),"ssim_ci":bootstrap_mean_ci(m["ssim"],cfg["seed"]+2,cfg["bootstrap_replicates"]),"ssim_global_approx":float(m["ssim_global_approx"].mean()),"n":nte})
            runs.append({"metadata":meta,"predictions":pred})
        if not runs: raise RuntimeError("decoder_seeds must contain at least one independent initialization")
        best_idx=int(np.argmin([r["metadata"]["best_validation_mse"] for r in runs]))
        chosen=runs[best_idx]; decoder_specs[name]=chosen["predictions"]
        mse_vals=[r["metadata"]["mse"] for r in runs]; psnr_vals=[r["metadata"]["psnr_db"] for r in runs]; ssim_vals=[r["metadata"]["ssim"] for r in runs]
        out["methods"][name]={"status":"PASS","selection_rule":"lowest validation MSE among independent attacker initializations; test metrics are reported only after selection",
            "n_attacker_initializations":len(runs),"initializations":[r["metadata"] for r in runs],
            "selected_attacker_seed":chosen["metadata"]["attacker_seed"],"mse":chosen["metadata"]["mse"],"mse_ci":chosen["metadata"]["mse_ci"],
            "psnr_db":chosen["metadata"]["psnr_db"],"psnr_ci":chosen["metadata"]["psnr_ci"],
            "ssim":chosen["metadata"]["ssim"],"ssim_ci":chosen["metadata"]["ssim_ci"],"ssim_global_approx":chosen["metadata"]["ssim_global_approx"],"n":nte,
            "across_initialization_mean_std":{"mse":{"mean":float(np.mean(mse_vals)),"std":float(np.std(mse_vals,ddof=1)) if len(mse_vals)>1 else 0.0},
                "psnr_db":{"mean":float(np.mean(psnr_vals)),"std":float(np.std(psnr_vals,ddof=1)) if len(psnr_vals)>1 else 0.0},
                "ssim":{"mean":float(np.mean(ssim_vals)),"std":float(np.std(ssim_vals,ddof=1)) if len(ssim_vals)>1 else 0.0}}}
    # Paired per-test-example differences use the same official test images for both decoders.
    unprotected_metrics=image_metrics(rawte,decoder_specs["unprotected_encoder_decoder"])
    protected_metrics=image_metrics(rawte,decoder_specs["protected_single_release_decoder"])
    paired={}
    for metric in ("mse","psnr","ssim"):
        delta=protected_metrics[metric]-unprotected_metrics[metric]
        paired[metric]={"protected_minus_unprotected_mean":float(np.mean(delta)),
            "ci":bootstrap_mean_ci(delta,cfg["seed"]+17,cfg["bootstrap_replicates"]),
            "per_example_differences":delta.astype(float).tolist(),
            "interpretation":"Protected minus unprotected on the same held-out examples. Positive MSE difference or negative PSNR/SSIM difference means worse protected reconstruction quality; these measurements alone are not a security certificate."}
    out["paired_differences_protected_minus_unprotected"]=paired
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows=[rawte[:8],decoder_specs["unprotected_encoder_decoder"][:8],decoder_specs["protected_single_release_decoder"][:8]]
        fig,axes=plt.subplots(3,8,figsize=(12,4))
        for r,row in enumerate(rows):
            for c,img in enumerate(row): axes[r,c].imshow(img.permute(1,2,0).clamp(0,1).numpy()); axes[r,c].axis("off")
        fig.tight_layout(); path=str(output_dir/"reconstruction_examples.png")
        if not __import__("pathlib").Path(path).exists(): fig.savefig(path,dpi=140)
        plt.close(fig); out["representative_examples_path"]=path
    except Exception as exc: out["representative_examples_status"]={"status":"BLOCKED","reason":str(exc)}
    return out

def attribute_inference_status(cfg):
    p=cfg.get("attribute_dataset")
    return {"status":"BLOCKED","reason":"No compatible dataset with genuine documented sensitive-attribute labels and a trained target model is configured. CIFAR-10 class labels are task labels and are not treated as sensitive attributes.",
        "setup_required":["Provide a documented dataset with genuine attribute labels and license/source metadata.","Provide or train a compatible target encoder/adapter on that dataset without synthetic labels.","Configure attribute_dataset and explicit disjoint attacker train/validation/test splits."],"configured_path":p,"metrics_not_reported":["accuracy","balanced_accuracy","AUROC"]}
