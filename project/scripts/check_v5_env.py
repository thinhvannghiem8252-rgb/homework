"""IS-RNA-Scout v5.0 云桌面环境预检脚本：核查 liger-kernel、TRL 参数、RNAfold -p 速度、显存与磁盘。"""
from __future__ import annotations

import inspect
import shutil
import time


def main():
    print("=== IS-RNA-Scout v5.0 Cloud Environment Check ===")
    # 1. Disk
    total, used, free = shutil.disk_usage("/")
    print(f"[Disk] Free: {free / (1024**3):.1f} GB / Total: {total / (1024**3):.1f} GB")

    # 2. Torch & GPU
    try:
        import torch
        print(f"[PyTorch] {torch.__version__} | CUDA={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"[GPU] {props.name} | VRAM={props.total_memory / (1024**3):.2f} GiB")
    except Exception as e:
        print(f"[PyTorch] ERROR: {e}")

    # 3. TRL & Liger-Kernel
    try:
        import trl
        from trl import GRPOConfig
        sig = inspect.signature(GRPOConfig.__init__).parameters
        print(f"[TRL] {trl.__version__} | use_liger_loss={'use_liger_loss' in sig} | loss_type={'loss_type' in sig} | epsilon_high={'epsilon_high' in sig}")
    except Exception as e:
        print(f"[TRL] ERROR: {e}")

    try:
        import liger_kernel
        print(f"[Liger-Kernel] INSTALLED ({getattr(liger_kernel, '__version__', 'unknown')})")
    except Exception:
        print("[Liger-Kernel] NOT INSTALLED (pip install liger-kernel 或启用 chunked loss)")

    # 4. ViennaRNA BPPM speed benchmark
    sample_rna = "GGGCGCUUGCGUAGCUAGCUAGCUGACUGACUGAUCGAUCG" * 6  # 246 nt
    t0 = time.perf_counter()
    try:
        import RNA  # type: ignore
        fc = RNA.fold_compound(sample_rna)
        fc.pf()
        _ = fc.bpp()
        print(f"[ViennaRNA Python bpp()] OK in {(time.perf_counter() - t0)*1000:.1f} ms (246 nt)")
    except Exception as e:
        print(f"[ViennaRNA Python bpp()] Unavailable ({e}), checking RNAfold CLI...")
        print(f"[RNAfold CLI] path={shutil.which('RNAfold')}")


if __name__ == "__main__":
    main()
