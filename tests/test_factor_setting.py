"""The factor-setting rule with each Oxford and Meuse task counted once (set_factors calibrate --once), on synthetic rows: CPU only."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import pandas as pd
    from experiments.core import config as F                                 # noqa: E402
    from experiments.factor_setting import set_factors as SF                 # noqa: E402
except ImportError as e:                                                      # pandas is a dev dependency
    pd = None; _why = str(e)


def _need():
    if pd is None:
        raise unittest.SkipTest(f"needs pandas and the experiments package: {_why}")


def test_once_rows_counts_each_task_once():
    _need()
    keys = [("MEUSE", "SOC_target"), ("MEUSE", "Clay_target"), ("MEUSE", "pH_target"), ("OXFNC", "SOC_target"), ("OXFNC", "pH_target"),
            ("OXF", "SOC_target"), ("OXF", "Clay_target"), ("B.204", "Clay_target"), ("B.204", "pH_target")]
    r = pd.DataFrame([dict(field=f, target=t, variant="J1p") for f, t in keys for _ in range(3)])
    kept = SF.once_rows(r)
    assert sorted(set(zip(kept.field, kept.target))) == sorted([("MEUSE", "SOC_target"), ("OXF", "SOC_target"), ("OXF", "Clay_target"),
                                                                ("B.204", "Clay_target"), ("B.204", "pH_target")])
    assert len(kept) == 5 * 3 and len(r) == 9 * 3                              # rows of kept tasks untouched; input not modified


def test_factor_for_reaches_coverage_target():
    _need()
    rng = np.random.default_rng(0); n = 4000
    r = pd.DataFrame(dict(variant="J1p", failed=False, V=1.0, df=np.inf, M=0.0, obs=rng.normal(0, 1.2, n),
                          block=np.where(np.arange(n) % 2 == 0, "field", "zone")))
    k, cov = SF.factor_for(r, "J1p")
    assert cov[k] >= F.COVERAGE_TARGET and cov[round(k - 0.05, 2)] < F.COVERAGE_TARGET  # the smallest factor on the grid that reaches 0.80
    assert abs(k - 1.2) <= 0.1                                                 # errors with sd 1.2 against a unit variance need a factor near 1.2
    assert F.KAPPA_OURS == 1.10 and F.KAPPA_ONCE == 1.15
