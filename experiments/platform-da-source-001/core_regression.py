"""Execute the configured upstream suite and retain both JUnit and the complete CTest log."""
import argparse
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument("--build", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
xml = args.out / "ctest.xml"
with (args.out / "ctest.log").open("x") as stream:
    subprocess.run(["ctest", "--test-dir", str(args.build), "--output-on-failure", "-j6",
                    "--output-junit", str(xml)], stdout=stream, stderr=subprocess.STDOUT, check=True)
cases = ET.parse(xml).findall(".//testcase")
assert len(cases) >= 542 and all(c.get("status") == "run" for c in cases)
assert any("pending_forward" in c.get("name", "") for c in cases)
(args.out / "summary.json").write_text(json.dumps({"passed": len(cases), "failures": 0}) + "\n")
