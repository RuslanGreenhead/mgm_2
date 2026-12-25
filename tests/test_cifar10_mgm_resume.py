"""Guard the only permitted launch change when extending an MGM pilot."""

import json
from pathlib import Path
import tempfile
import unittest

from experiments.cifar10_mgm_ot.run import record_launch


class ResumeLaunchTests(unittest.TestCase):
    def test_duration_can_extend_but_other_settings_cannot_change(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            initial = {
                "upstream_revision": "pinned",
                "checkout": "mgm-author",
                "command": ["train.py", "--seed=67", "--duration=12.0", "--critic-steps-per-g=2"],
            }
            record_launch(run, initial, resume=False)
            (run / "training-state-012000.pt").write_bytes(b"state")

            extended = {**initial, "command": [
                "train.py", "--seed=67", "--duration=20.0", "--critic-steps-per-g=2"]}
            record_launch(run, extended, resume=True)
            self.assertEqual(json.loads((run / "launch.json").read_text()), extended)
            self.assertEqual(json.loads((run / "launch-history.jsonl").read_text()), initial)

            changed_seed = {**extended, "command": [
                "train.py", "--seed=68", "--duration=20.0", "--critic-steps-per-g=2"]}
            with self.assertRaisesRegex(ValueError, "Resume settings differ"):
                record_launch(run, changed_seed, resume=True)
            with self.assertRaisesRegex(ValueError, "Resume settings differ"):
                record_launch(run, {**extended, "command": [
                    "train.py", "--seed=67", "--duration=12.0", "--critic-steps-per-g=2"]}, resume=True)
            (run / "training-state-020000.pt").write_bytes(b"state")
            with self.assertRaisesRegex(ValueError, "Resume duration must exceed"):
                record_launch(run, extended, resume=True)


if __name__ == "__main__":
    unittest.main()
