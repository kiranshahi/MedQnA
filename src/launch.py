import sys
import subprocess
from pathlib import Path

import torch

def main():
    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("No CUDA GPUs available.")

    print(f"Detected {gpu_count} GPU(s)")

    for i in range(gpu_count):
        gpu = torch.cuda.get_device_properties(i)

        print(f"GPU {i}: {gpu.name} | VRAM: {gpu.total_memory / 1024**3:.2f} GB")

    train_script = Path(__file__).resolve().parent / "train.py"

    if gpu_count > 1:
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpu_count}", str(train_script)]
    else:
        command = [sys.executable, str(train_script)]

    command += sys.argv[1:]

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()