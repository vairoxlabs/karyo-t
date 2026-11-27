import numpy as np
import pytest

from karyo.data import midog

HAVE_DATA = (midog.ROOT / "datasets_xvalidation.csv").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="MIDOG++ not downloaded")


@needs_data
def test_cases_and_points():
    cases = midog.load_cases()
    assert len(cases) == 503
    points = midog.load_points(cases)
    labels = np.concatenate([l for _, l in points.values()])
    assert (labels == 0).sum() == 11937 and (labels == 1).sum() == 14349


@needs_data
@pytest.mark.parametrize("held_out", ["canine lymphoma", "human neuroendocrine tumor", "human melanoma"])
def test_split_is_by_case_and_excludes_held_out(held_out):
    cases = midog.load_cases()
    train, val, test = midog.split_cases(cases, held_out)
    assert not set(train) & set(val) and not set(train + val) & set(test)
    assert all(cases[i]["tumor"] != held_out and cases[i]["split"] == "train" for i in train + val)
    assert all(cases[i]["tumor"] == held_out and cases[i]["split"] == "test" for i in test)
    # 20% of every training tumour goes to validation
    for tumor in {cases[i]["tumor"] for i in train}:
        n_val = sum(cases[i]["tumor"] == tumor for i in val)
        n_all = n_val + sum(cases[i]["tumor"] == tumor for i in train)
        assert n_val == round(0.2 * n_all)


@needs_data
def test_split_is_deterministic():
    cases = midog.load_cases()
    assert midog.split_cases(cases, "human melanoma") == midog.split_cases(cases, "human melanoma")
