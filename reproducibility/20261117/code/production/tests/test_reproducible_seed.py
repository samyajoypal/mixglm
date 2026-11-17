import os
from pathlib import Path
import subprocess
import sys
import unittest

from mixglm.selection.beam_search import _stable_model_seed


class StableSeedTests(unittest.TestCase):
    def test_seed_is_independent_of_python_hash_randomization(self):
        source = (
            "from mixglm.selection.beam_search import _stable_model_seed; "
            "print(_stable_model_seed(42, "
            "((\"poisson\", \"nb2\"), ((\"lam\", 0.5),), \"random\")))"
        )
        root = Path(__file__).resolve().parents[1]
        values = []
        for salt in ("1", "1827", "random"):
            env = dict(os.environ, PYTHONHASHSEED=salt,
                       PYTHONPATH=str(root / "src"), OPENBLAS_NUM_THREADS="1")
            values.append(subprocess.check_output(
                [sys.executable, "-c", source], env=env, text=True).strip())
        self.assertEqual(len(set(values)), 1)

    def test_none_is_preserved_and_keys_distinguished(self):
        self.assertIsNone(_stable_model_seed(None, ("poisson",)))
        self.assertNotEqual(_stable_model_seed(42, ("poisson",)),
                            _stable_model_seed(42, ("nb2",)))
        self.assertEqual(_stable_model_seed(42, ("poisson",)),
                         _stable_model_seed(42, ("poisson",)))

    def test_nonfinite_key_is_rejected(self):
        with self.assertRaises(ValueError):
            _stable_model_seed(42, (float("nan"),))


if __name__ == "__main__":
    unittest.main()
