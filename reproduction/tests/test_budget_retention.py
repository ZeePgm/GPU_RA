"""Check Linux budget selection against the original offer and case receipts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import retention as R


class BudgetSelectionTest(unittest.TestCase):
    case = 'PLAT-P1-M0-L'
    path = 'data/PLAT-P1-M0-L/controlled/budget-intervals.jsonl'

    def test_trace_types_stay_separate(self):
        R.trace_name(self.path, budget_only=True)
        with self.assertRaises(ValueError):
            R.trace_name(self.path)
        for name in ('chunks.jsonl', 'logits.f32', '../controlled/budget-intervals.jsonl'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                R.trace_name(self.path.replace('budget-intervals.jsonl', name), budget_only=True)
        with self.assertRaises(ValueError):
            R.trace_name(self.path.replace('controlled', 'negative'), budget_only=True)

    def test_proposal_must_match_sealed_bytes(self):
        root = Path(__file__).resolve().parents[2]
        revision = R.E.git_text(root, 'rev-parse', 'HEAD')
        row = {'path': self.path, 'bytes': 32, 'sha256': 'a' * 64}
        manifest = {'experiment_id': 'test', 'run_id': 'r1', 'files': [row]}
        offer = {'experiment_id': 'test', 'root': '/fixture', 'runs': {'r1': {'files': [row], 'bytes': 32}}}
        with patch.object(R.E, 'git_file', return_value=R.E.encoded(offer)):
            source, rows = R.budget_selection(root, manifest, revision)
            self.assertEqual(rows, [row])
            self.assertEqual(source['sha256'], R.E.sha_bytes(R.E.encoded(offer)))
            manifest['files'] = [dict(row, sha256='b' * 64)]
            with self.assertRaises(ValueError):
                R.budget_selection(root, manifest, revision)

    def test_failed_case_is_ineligible(self):
        ids = {'experiment_id': 'test', 'run_id': 'r1'}
        receipt = dict(ids, schema='gpu_ra.stage_receipt.v2', endpoint='linux-sm89')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'data').mkdir()
            for verdict in ('passed', 'failed'):
                receipt['cases'] = [{'case_id': self.case, 'verdict': verdict}]
                (folder / 'data/stage-receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
                if verdict == 'passed':
                    R.check_budget_cases(folder, ids, [{'path': self.path}])
                else:
                    with self.assertRaises(ValueError):
                        R.check_budget_cases(folder, ids, [{'path': self.path}])


if __name__ == '__main__':
    unittest.main()
