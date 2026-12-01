"""Generate the Linux PowerShell launcher with the same begin/complete receipts."""
import json
from pathlib import Path
import re
import sys


def generate(root, record, run_dir, bundles):
    paths = {
        'PYTHON': sys.executable, 'SCRIPT': root / 'reproduction/experiment.py',
        'SOURCE': root / 'reproduction/run_job_linux.c', 'DATA': bundles,
        'ROOT': root, 'RUN_DIR': run_dir, 'RESOURCE': record['resource_root'],
        'ID': record['experiment_id'], 'RUN': record['run_id'], 'TOKEN': record['launch_token'],
        'SHA': record['command_sha256'], 'COMMIT': record['code_commit'],
        'INPUTS': json.dumps(record['inputs'], ensure_ascii=False),
    }
    template = (Path(__file__).with_name('launch_linux.ps1.in')).read_text(encoding='utf-8')
    return re.sub(r'@@([A-Z_]+)@@', lambda m: "'" + str(paths[m[1]]).replace("'", "''") + "'",
                  template).encode('utf-8')
