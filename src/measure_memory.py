
import subprocess
import sys
import time

import psutil

command = [
    sys.executable,
    "-m",
    "src.extract_dataset_features",
    "--split", "val",
    "--size", "96",
]

process = subprocess.Popen(command)
parent = psutil.Process(process.pid)

peak_mb = 0.0
start = time.perf_counter()

while process.poll() is None:
    try:
        processes = [parent] + parent.children(recursive=True)
        total_bytes = 0

        for p in processes:
            try:
                total_bytes += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        peak_mb = max(peak_mb, total_bytes / (1024 ** 2))
    except psutil.NoSuchProcess:
        pass

    time.sleep(0.02)

return_code = process.wait()
elapsed = time.perf_counter() - start

print("\n========== MEMORY BENCHMARK ==========")
print("Method: Handcrafted feature extraction")
print("Dataset: VAL (736 images)")
print("Resolution: 96x96")
print(f"Peak observed RAM: {peak_mb:.2f} MiB")
print(f"Total elapsed time: {elapsed:.2f} s")
print(f"Process exit code: {return_code}")
print("======================================")

if return_code != 0:
    sys.exit(return_code)
