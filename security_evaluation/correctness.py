"""Executable arithmetic, matrix, noise, receiver-input, and surrogate checks."""
from __future__ import annotations
import time
import torch
from models.mlpo_operator import MLPOOperator
from .attacks import modular_rank_and_inverse

def evaluate_bounded_error_sufficient_condition(q=17, B=2, m=64, k=64, eta=0.0):
    """Evaluate the supplied sufficient-condition inequality; does not prove its theorem."""
    import math
    if q <= 1 or B < 0 or m < 1 or k < 1:
        raise ValueError("q must exceed one, B must be nonnegative, and m/k must be positive")
    lhs = k * math.log2(q / (4 * B + 1))
    rhs = m * math.log2(q) + float(eta)
    return {"status":"SATISFIED" if lhs >= rhs else "NOT_SATISFIED",
        "q":q,"B":B,"m":m,"k":k,"eta":float(eta),"lhs":lhs,"rhs":rhs,
        "margin_lhs_minus_rhs":lhs-rhs,
        "interpretation":"This is a stated sufficient condition only. Failure to satisfy it does not establish that uniqueness is impossible.",
        "derivation_status":"NOT_INDEPENDENTLY_VERIFIED",
        "derivation_reason":"The repository does not identify the theorem source and full assumptions needed to independently verify the derivation or direction."}


def run_correctness_tests(seed=20261017, noise_draws=20000):
    results=[]; started=time.perf_counter()
    def check(name, fn):
        t=time.perf_counter()
        try: results.append({"name":name,"status":"PASS","seconds":time.perf_counter()-t,"details":fn()})
        except Exception as exc: results.append({"name":name,"status":"FAIL","seconds":time.perf_counter()-t,"error":f"{type(exc).__name__}: {exc}"})
    def fixed_parameters():
        op=MLPOOperator(matrix_seed=71017)
        got=(op.q,op.gamma,op.sigma,op.bound,op.beta,op.A.shape[0],op.A.shape[1])
        assert got==(17,4,1.0,2,1.0,64,64),got
        return {"q":got[0],"gamma":got[1],"sigma":got[2],"B":got[3],"beta":got[4],"m":got[5],"k":got[6]}
    def rounding():
        op=MLPOOperator(matrix_seed=71017)
        x=torch.tensor([-.625,-.375,.125,.375],dtype=torch.float64)
        t=torch.floor(op.gamma*x+0.5).long().tolist()
        assert t==[-2,-1,1,2],t
        return {"inputs":x.tolist(),"rounded":t,"tie_rule":"floor(gamma*h + 1/2), ties toward +infinity"}
    def centering():
        vals=torch.tensor([-35,-26,-18,-9,-8,-1,0,8,9,17,26,35],dtype=torch.int64)
        got=MLPOOperator.center(vals).tolist()
        expected=[-1,8,-1,8,-8,-1,0,8,-8,0,-8,1]
        assert got==expected,(got,expected)
        assert all(-8<=v<=8 for v in got)
        return {"input":vals.tolist(),"centered":got,"expected":expected,"range":"[-8,8]"}
    def matrix():
        a=MLPOOperator(matrix_seed=71017); b=MLPOOperator(matrix_seed=71017); c=MLPOOperator(matrix_seed=71018)
        assert torch.equal(a.A,b.A); assert not torch.equal(a.A,c.A)
        s=torch.arange(64,dtype=torch.int64).remainder(17)
        exact=torch.remainder(s @ a.A.T,17)
        manual=torch.tensor([sum(int(s[j])*int(a.A[i,j]) for j in range(64))%17 for i in range(64)],dtype=torch.int64)
        assert torch.equal(exact,manual)
        return {"same_seed_identical":True,"different_seed_differs":True,"projection":"row-vector s @ A.T mod 17","dimensions":list(a.A.shape)}
    def noise():
        op=MLPOOperator(matrix_seed=71017); gen=torch.Generator(device="cpu").manual_seed(seed)
        sample=op.sample_noise((noise_draws,),device=torch.device("cpu"),generator=gen)
        vals=op.noise_values.cpu(); probs=op.noise_probs.cpu()
        freq=torch.stack([(sample==v).sum() for v in vals]).double()/noise_draws
        errors=(freq-probs).abs()
        maxdiff=float(errors.max())
        tolerance=torch.maximum(torch.full_like(probs,0.01),5.0*torch.sqrt(probs*(1-probs)/noise_draws))
        assert set(sample.unique().tolist()).issubset(set(vals.tolist()))
        assert bool(torch.all(errors < tolerance)),{"errors":errors.tolist(),"tolerance":tolerance.tolist()}
        return {"draws":noise_draws,"support":vals.tolist(),"theoretical_probabilities":probs.tolist(),"empirical_probabilities":freq.tolist(),"absolute_frequency_errors":errors.tolist(),"statistical_tolerance_by_category":tolerance.tolist(),"max_abs_frequency_error":maxdiff}
    def surrogate():
        op=MLPOOperator(matrix_seed=71017); h=torch.randn(3,64,requires_grad=True); upstream=torch.randn(3,64)
        out=op(h); (out*upstream).sum().backward()
        expected=op.beta*op.gamma*(upstream @ op.M)
        err=float((h.grad-expected).abs().max()); assert err<1e-5,err
        return {"expected_row_batch_gradient":"beta*gamma*upstream @ M","max_abs_gradient_error":err}
    def normalized():
        op=MLPOOperator(matrix_seed=71017); h=torch.randn(4,64)
        z=op.exact_forward(h,generator=torch.Generator(device="cpu").manual_seed(seed))
        assert z.shape==h.shape and z.dtype==h.dtype
        assert float(z.min())>=-8/17-1e-6 and float(z.max())<=8/17+1e-6
        ints=torch.round(z*17).long(); assert torch.equal(z,ints.to(z.dtype)/17)
        assert bool(torch.all((ints>=-8)&(ints<=8)))
        return {"shape":list(z.shape),"range":[float(z.min()),float(z.max())],"scale":"centered residue / 17"}
    def rank():
        op=MLPOOperator(matrix_seed=71017); info=modular_rank_and_inverse(op.A.T,17)
        if info["inverse"] is not None:
            ident=torch.remainder(op.A.T @ info["inverse"],17)
            assert torch.equal(ident,torch.eye(64,dtype=torch.int64))
        return {"field":"F_17","matrix_dimensions":[64,64],"rank":info["rank"],"noiseless_inverse_available":info["inverse"] is not None,
            "bounded_error_uniqueness_theorem":{"status":"BLOCKED","reason":"No formal sufficient-condition expression was found in checked repository source; rank is not presented as a bounded-error security certificate."}}
    def theorem_condition():
        result=evaluate_bounded_error_sufficient_condition(q=17,B=2,m=64,k=64,eta=0.0)
        assert result["status"]=="NOT_SATISFIED",result
        assert result["lhs"] < result["rhs"]
        assert "does not establish" in result["interpretation"]
        return result
    checks=[("fixed_parameters_q17_gamma4_sigma1_B2_beta1_m64_k64",fixed_parameters),("quantization_rounding_negative_and_half_ties",rounding),("centered_residue_conversion",centering),("deterministic_matrix_and_exact_modular_projection",matrix),("discrete_noise_support_and_sampling_frequencies",noise),("surrogate_backward_gradient",surrogate),("normalized_receiver_input_consistency",normalized),("finite_field_rank_and_theorem_scope",rank),("bounded_error_sufficient_condition_arithmetic",theorem_condition)]
    for name,fn in checks: check(name,fn)
    return {"status":"PASS" if all(r["status"]=="PASS" for r in results) else "FAIL","n_tests":len(results),"n_pass":sum(r["status"]=="PASS" for r in results),"n_fail":sum(r["status"]=="FAIL" for r in results),"runtime_seconds":time.perf_counter()-started,"tests":results}
