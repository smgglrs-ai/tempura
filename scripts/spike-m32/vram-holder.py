import torch, time, sys
target_gb = float(sys.argv[1])
held = []
alloc_gb = 0.0
while alloc_gb < target_gb:
    try:
        held.append(torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device="cuda"))  # 256MB blocks
        alloc_gb += 0.25
    except RuntimeError:
        break
free, total = torch.cuda.mem_get_info()
print(f"HOLDER holding={alloc_gb:.2f}GB free={free/2**30:.2f}GB", flush=True)
while True:
    time.sleep(60)
