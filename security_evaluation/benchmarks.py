"""Utility and component-level efficiency benchmarks."""
from __future__ import annotations
import time, platform
import numpy as np
import torch

def _sync(device):
    if device.type=="cuda": torch.cuda.synchronize(device)

def _measure(fn, device, warmup=5, repeats=20):
    for _ in range(warmup): fn()
    _sync(device); values=[]
    for _ in range(repeats):
        _sync(device); t=time.perf_counter(); fn(); _sync(device); values.append(time.perf_counter()-t)
    return {"mean_ms":float(np.mean(values)*1000),"std_ms":float(np.std(values,ddof=1)*1000) if len(values)>1 else 0.0,
        "p50_ms":float(np.median(values)*1000),"p95_ms":float(np.quantile(values,.95)*1000),"repetitions":repeats}

@torch.no_grad()
def run_efficiency(baseline, protected, test_dataset, device, cfg):
    n=min(int(cfg["max_eval_samples"]),len(test_dataset)); batch_size=128
    x=torch.stack([test_dataset[i][0] for i in range(min(batch_size,n))]).to(device)
    model=protected; model.eval(); baseline.eval()
    features=model.encoder(x)
    adapted=model.adapter(features)
    bound=float(getattr(model,"adapter_bound",1)); temp=float(getattr(model,"adapter_tanh_temperature",1))
    bounded=bound*torch.tanh(adapted/(bound*temp))
    def enc(): return model.encoder(x)
    def adapter(): return model.adapter(features)
    def quantization():
        return torch.floor(model.operator.gamma*bounded+.5).to(torch.int64)
    quantized=quantization()
    def reduce_mod_q(): return torch.remainder(quantized,model.operator.q)
    state=reduce_mod_q()
    cpu_state=state.detach().cpu()
    def cpu_modular(): return torch.remainder(cpu_state @ model.operator.A.T.cpu(),model.operator.q)
    cpu_generator=torch.Generator(device="cpu").manual_seed(20261017)
    def noise_generation(): return model.operator.sample_noise(tuple(bounded.shape),device=device,generator=cpu_generator)
    def quant_projection_noise(): return model.operator(bounded)
    z=model.operator(bounded)
    def receiver(): return model.receiver(z)
    def end_to_end(): return model(x)
    def unprotected(): return baseline(x)
    timings={
        "encoder":_measure(enc,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "adapter":_measure(adapter,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "quantization":_measure(quantization,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "modular_reduction":_measure(reduce_mod_q,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "noise_generation":_measure(noise_generation,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "quantization_projection_noise_end_to_end":_measure(quant_projection_noise,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "receiver":_measure(receiver,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "end_to_end_protected":_measure(end_to_end,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "end_to_end_unprotected":_measure(unprotected,device,cfg["warmup"],cfg["benchmark_repeats"]),
        "cpu_exact_int64_modular_projection":_measure(cpu_modular,torch.device("cpu"),max(1,cfg["warmup"]//2),cfg["benchmark_repeats"]),
    }
    batch_throughput={}
    for bs in (1,32,128):
        if bs>len(test_dataset): continue
        xb=torch.stack([test_dataset[i][0] for i in range(bs)]).to(device)
        def pfn(xb=xb): return model(xb)
        def ufn(xb=xb): return baseline(xb)
        pt=_measure(pfn,device,max(1,cfg["warmup"]//2),max(5,cfg["benchmark_repeats"]//2))
        ut=_measure(ufn,device,max(1,cfg["warmup"]//2),max(5,cfg["benchmark_repeats"]//2))
        batch_throughput[str(bs)]={"protected_samples_per_second":float(bs/(pt["mean_ms"]/1000)),
            "unprotected_samples_per_second":float(bs/(ut["mean_ms"]/1000)),"protected_mean_ms":pt["mean_ms"],"unprotected_mean_ms":ut["mean_ms"]}
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(3): model(x)
        _sync(device); peak=int(torch.cuda.max_memory_allocated(device))
    else: peak=None
    matrix=model.operator.A
    return {"status":"PASS","hardware":{"platform":platform.platform(),"device":str(device),"device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor(),
        "torch":torch.__version__,"cuda_version":torch.version.cuda,"precision":str(x.dtype),"batch_size":len(x),"warmup_iterations":cfg["warmup"],"measurement_repetitions":cfg["benchmark_repeats"]},
        "timings":timings,"peak_gpu_memory_bytes":peak,
        "communication_and_storage":{"public_projection_matrix":{"shape":list(matrix.shape),"dtype":str(matrix.dtype),"bytes":matrix.numel()*matrix.element_size()},
            "protected_representation_float32_bytes_per_sample":64*4,"centered_integer_int64_bytes_per_sample":64*8,
            "theoretical_5bit_packed_residue_bytes_per_sample":40,"note":"5-bit packing is a theoretical encoding size; the repository does not currently implement a packed wire format."},
        "throughput_samples_per_second":{"batch_sizes":batch_throughput,"protected_batch128":float(len(x)/(timings["end_to_end_protected"]["mean_ms"]/1000)),"unprotected_batch128":float(len(x)/(timings["end_to_end_unprotected"]["mean_ms"]/1000))},
        "interpretation":"CPU exact int64 projection is timed separately from GPU floating-point encoder/adapter/receiver operations; CUDA timing uses synchronization."}
