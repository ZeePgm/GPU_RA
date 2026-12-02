"""CPU-only regression checks of the V2 acceptance revision."""
import array
import json
from pathlib import Path
import tempfile
import unittest

import acceptance_rules as R


class AcceptanceTest(unittest.TestCase):
    def test_dependency_revision(self):
        original = {c["id"]: c for c in R.load(R.HERE / "cases-v2.json")["cases"]}
        current = R.catalog()["cases"]
        for c in current:
            old = original[c["id"]]
            expected = [p for p in old["requires"].get("prior_case_refs", []) if p != "PLAT-P0-IDENTITY"]
            self.assertEqual(c["requires"].get("prior_case_refs", []), expected)
        p0 = next(c for c in current if c["id"] == "PLAT-P0-IDENTITY")
        self.assertTrue(any(c["id"] == "full_witness_equality" and c["expected"] for c in original[p0["id"]]["expected"]["checks"]))
        self.assertNotIn("full_witness_equality", [c["id"] for c in p0["expected"]["checks"]])
        self.assertIn("full_witness_equality", p0["observations"])

    def test_all_comparison_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fixture" / "data" / "PLAT-P0-IDENTITY"
            commands = []
            for tag, setting in (("tf32-unset", None), ("tf32-zero", "0")):
                leg = folder / tag
                leg.mkdir(parents=True)
                effective = dict.fromkeys(("gpu_ra_sha256", "llama_sha256", "ggml_cuda_sha256", "model_sha256", "prompt_sha256"), "a"*64)
                effective.update(profile="p0_ptx_numeric_reference_v1", reference=True, eventlab_enabled=False, tf32_before_cuda=setting,
                                 cublas_compute_type="f32", max_new_tokens=2)
                data = dict(status="passed", drained=True, tokens=[0, 0], prompt_tokens=[4],
                            effective=effective, epochs=[{"input_count": 1, "requests": 0}]*2)
                log = folder / (tag + ".stdout")
                log.write_text(json.dumps(data), encoding="utf-8")
                commands.append({"argv": ["ref", "--verify-dir", str(leg)], "exit_code": 0, "stdout_sha256": R.sha(log)})
                for name in R.MODEL_FILES[:2]:
                    (leg / name).write_bytes((array.array("f", [1.0])*151936).tobytes())
                (leg / "kv.bin").write_bytes(b"kv1")
            receipt = {"case_id": folder.name, "commands": commands}
            def observed():
                r = R.compare_p0(folder, receipt, "fixture")
                return r["comparison"], r["full_witness_equality"]
            self.assertEqual(observed(), ("IDENTICAL", True))
            (folder / "tf32-zero/kv.bin").write_bytes(b"kv2")
            self.assertEqual(observed(), ("DIFFERENT", False))
            with self.assertRaises(R.NumericalMismatch):
                R.compare_outputs(folder, R.MODEL_FILES, ("tf32-unset","tf32-zero"))
            log = folder / "tf32-zero.stdout"
            data["effective"]["tf32_before_cuda"] = None
            log.write_text(json.dumps(data), encoding="utf-8")
            commands[1]["stdout_sha256"] = R.sha(log)
            self.assertEqual(observed(), ("INCONCLUSIVE", None))
            data["effective"]["tf32_before_cuda"] = "0"
            log.write_text(json.dumps(data), encoding="utf-8")
            commands[1]["stdout_sha256"] = R.sha(log)
            (folder / "tf32-zero/logits-1.f32").unlink()
            self.assertEqual(observed(), ("INCONCLUSIVE", None))


if __name__ == "__main__":
    unittest.main()
