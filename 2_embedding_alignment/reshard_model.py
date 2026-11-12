import json, os, struct, torch
from safetensors.torch import save_file

SRC_DIR = "aligned_llama3_hindi"
SRC = os.path.join(SRC_DIR, "model.safetensors")
MAX_SHARD = 2 * 1024**3   # about 2 GB per file
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
      "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8, "BOOL": torch.bool}

# read only the small header that lists every tensor's name, shape and position
with open(SRC, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    base = 8 + n
header.pop("__metadata__", None)
names = sorted(header, key=lambda k: header[k]["data_offsets"][0])

# plan which tensors go into which file
shards, cur, size = [], [], 0
for k in names:
    s, e = header[k]["data_offsets"]
    if cur and size + (e - s) > MAX_SHARD:
        shards.append(cur); cur, size = [], 0
    cur.append(k); size += e - s
if cur:
    shards.append(cur)
N = len(shards)

# copy tensors into the new files, one file at a time (low memory use)
weight_map, total = {}, 0
with open(SRC, "rb") as f:
    for i, keys in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{N:05d}.safetensors"
        tensors = {}
        for k in keys:
            info = header[k]
            s, e = info["data_offsets"]
            f.seek(base + s)
            buf = bytearray(f.read(e - s))
            dtype = DT[info["dtype"]]
            tensors[k] = (torch.frombuffer(buf, dtype=dtype).reshape(info["shape"])
                          if e > s else torch.empty(info["shape"], dtype=dtype))
            weight_map[k] = fname
            total += e - s
        save_file(tensors, os.path.join(SRC_DIR, fname), metadata={"format": "pt"})
        print(f"wrote {fname}  ({len(keys)} tensors)")
        del tensors

with open(os.path.join(SRC_DIR, "model.safetensors.index.json"), "w") as f:
    json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
print(f"Done: {N} files, {round(total / 1024**3, 2)} GB, {len(weight_map)} tensors")
