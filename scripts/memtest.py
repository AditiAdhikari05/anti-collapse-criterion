"""One forward+backward of the JEPA (VICReg loss) per micro-batch size; prints peak GPU memory and s/step.
Random inputs, no dataset. Usage: python scripts/memtest.py [--batches 8 32 64] [--device cuda]"""
import argparse, sys, time, pathlib, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from physics_jepa.model import get_model_and_loss_cnn

ap = argparse.ArgumentParser()
ap.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64])
ap.add_argument("--device", default="cuda")
ap.add_argument("--res", type=int, default=224)
a = ap.parse_args()

# values from configs/train_activematter_fall26.yaml
enc, pred, loss_fn = get_model_and_loss_cnn([16, 32, 64, 128, 128], [3, 3, 3, 9, 3], 4, in_chans=11,
                                            sim_coeff=2, std_coeff=40, cov_coeff=2)
enc, pred = enc.to(a.device), pred.to(a.device)
n = sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in pred.parameters())
print(f"params: {n/1e6:.2f}M | gpu: {torch.cuda.get_device_name(0) if a.device == 'cuda' else 'cpu'}", flush=True)

def step(B):
    x = torch.randn(B, 11, 4, a.res, a.res, device=a.device)
    y = torch.randn(B, 11, 4, a.res, a.res, device=a.device)
    ce, te = enc(x), enc(y)
    out = pred(ce)
    loss = loss_fn(out, te)["loss"] if out.dim() == 5 else loss_fn(out.unsqueeze(2), te.unsqueeze(2))["loss"]
    loss.backward()
    enc.zero_grad(set_to_none=True); pred.zero_grad(set_to_none=True)

for B in a.batches:
    try:
        if a.device == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        step(B)                                   # warmup (cudnn autotune, allocator)
        if a.device == "cuda": torch.cuda.synchronize()
        t = time.time(); step(B)
        if a.device == "cuda": torch.cuda.synchronize()
        dt = time.time() - t
        mem = torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda" else float("nan")
        print(f"micro-batch {B:3d}: peak {mem:6.2f} GiB | {dt:6.2f} s/step | {B/dt:6.1f} samples/s", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"micro-batch {B:3d}: OOM", flush=True)
        torch.cuda.empty_cache()
