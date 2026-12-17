import json
import tempfile
import unittest
from pathlib import Path

from fastwam.models.wan22.mddit_policy import (
    MD_DIT_CACHE,
    MD_DIT_FULL,
    load_mddit_static_policy,
    summarize_mddit_static_policy,
)


class MDDiTStaticPolicyTest(unittest.TestCase):
    def _all_full(self, steps=3, layers=4):
        return [[MD_DIT_FULL] * layers for _ in range(steps)]

    def test_loads_dict_and_summarizes(self):
        matrix = self._all_full()
        matrix[1][2] = MD_DIT_CACHE
        payload = {
            "version": 1,
            "num_inference_steps": 3,
            "num_layers": 4,
            "states": matrix,
        }
        loaded = load_mddit_static_policy(
            payload, num_inference_steps=3, num_layers=4
        )
        self.assertEqual(loaded, matrix)
        summary = summarize_mddit_static_policy(loaded)
        self.assertEqual(summary["state_counts"], {"skip": 0, "cache": 1, "full": 11})

    def test_loads_json_file(self):
        payload = {"states": self._all_full()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = load_mddit_static_policy(
                str(path), num_inference_steps=3, num_layers=4
            )
        self.assertEqual(loaded, payload["states"])

    def test_rejects_wrong_shape(self):
        with self.assertRaisesRegex(ValueError, "expected 3"):
            load_mddit_static_policy(
                self._all_full(steps=2), num_inference_steps=3, num_layers=4
            )

    def test_rejects_invalid_state(self):
        matrix = self._all_full()
        matrix[2][1] = 3
        with self.assertRaisesRegex(ValueError, "expected 0, 1, or 2"):
            load_mddit_static_policy(
                matrix, num_inference_steps=3, num_layers=4
            )

    def test_requires_full_first_step(self):
        matrix = self._all_full()
        matrix[0][1] = MD_DIT_CACHE
        with self.assertRaisesRegex(ValueError, "step 1"):
            load_mddit_static_policy(
                matrix, num_inference_steps=3, num_layers=4
            )


if __name__ == "__main__":
    unittest.main()
