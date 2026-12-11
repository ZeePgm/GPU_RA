import configparser
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/runtime"))
from source_session import TIME


def case(image, path, channels=2, slots=2, stripe=4096, sense=15000000,
         mode="ram_store", record=True, name="address-ramp", remap="identity", base=0):
    c = configparser.ConfigParser()
    c.read(ROOT / "third_party/hbf-eventlab/experiments/simulated_gpu/gpt2/config/gpt2-eventlab-device.ini")
    c["device.geometry"].update({"host_channels": str(channels), "dies_per_channel":"1", "banks_per_die":"1"})
    c["execution.bank_cache"] = {"pages_per_bank": str(slots)}
    c["host"]["write_mode"] = "fragment64" if stripe < 4096 else "burst4096"
    c["address"]["interleave_bytes"] = str(stripe)
    c["execution.media_timing"]["sense_ps"] = str(sense)
    buf = io.StringIO()
    c.write(buf, space_around_delimiters=False)
    return {"effective_ini": buf.getvalue(), "gpu_remap": remap, "gpu_mshrs": 16, "gpu_max_outstanding": 32,
            "gpu_issue_width": 4, "data_mode": mode, "store_path": str(path), "time": TIME,
            "workload": {"object": name, "global_base": base, "bytes": len(image), "semantics": "immutable_image_v1"},
            "record_selections": record, "ticket_limit": 8,"fragment_limit": 2048}
