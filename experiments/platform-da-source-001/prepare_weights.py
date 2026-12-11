"""Extract and identify an immutable row range from a real safetensors shard."""
import argparse
import json
from pathlib import Path
import struct
from cases import ROOT
from source_session import identity, put, sha

p=argparse.ArgumentParser()
p.add_argument("--shard",type=Path,required=True)
p.add_argument("--object",required=True)
p.add_argument("--first-row",type=int,default=0)
p.add_argument("--rows",type=int,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
with a.shard.open("rb") as stream:
    header_size=struct.unpack("<Q",stream.read(8))[0]
    meta=json.loads(stream.read(header_size))[a.object]
    height,width=meta["shape"]
    if not (0<=a.first_row<a.first_row+a.rows<=height) or meta["dtype"] not in ("BF16","F16"):
        raise ValueError("unsupported matrix range")
    offset=a.first_row*width*2
    stream.seek(8+header_size+meta["data_offsets"][0]+offset)
    raw=stream.read(a.rows*width*2)
    if len(raw)!=a.rows*width*2: raise ValueError("short selected tensor")
if meta["dtype"]=="BF16":
    weights=b"".join(struct.pack("<e",struct.unpack("<f",struct.pack("<I",n<<16))[0])
                     for n, in struct.iter_unpack("<H",raw))
else:
    weights=raw
(a.out/"selected.fp16").write_bytes(weights)
(a.out/"source.bin").write_bytes(raw)
put(a.out/"summary.json",{"status":"passed","object":a.object,"source_dtype":meta["dtype"],"execution_dtype":"F16",
    "shape":[height,width],"first_row":a.first_row,"selected_rows":a.rows,"object_byte_offset":offset,
    "bytes":len(weights),"source_sha256":sha(raw),"image_sha256":sha(weights),"shard_sha256":identity(a.shard)})
