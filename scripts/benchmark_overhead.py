# scripts/benchmark_overhead.py
import torch
import time

def measure_cuda_overhead(model, input_tensor, device, num_warmup=20, num_runs=100):
    model.eval()
    model.to(device)
    input_tensor = input_tensor.to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_tensor)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = model(input_tensor)
        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event) / num_runs
    else:
        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = model(input_tensor)
        elapsed_time_ms = ((time.time() - start_time) / num_runs) * 1000.0

    return elapsed_time_ms