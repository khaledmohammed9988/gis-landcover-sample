import json
from pathlib import Path

import numpy as np
import pytest

from assiut_landcover import cli, experiment, report
from assiut_landcover.config import Experiment

FAST = ["--n-samples", "1500", "--block-px", "16", "--folds", "3", "--repeats", "1",
        "--trees", "10", "--n-boot", "50", "--min-class-share", "0.002"]


def test_block_ids():
    ids = experiment.block_ids((4, 6), 2)
    assert ids[0, 0] == 0 and ids[0, 5] == 2 and ids[3, 0] == 3 and ids[3, 5] == 5


def test_block_split_never_shares_a_block():
    rng = np.random.default_rng(0)
    y, blocks = rng.integers(0, 3, 600), rng.integers(0, 20, 600)
    seen = []
    for train, test in experiment.split("block", y, blocks, 4, 0):
        assert not set(blocks[train]) & set(blocks[test])
        seen.extend(test)
    assert sorted(seen) == list(range(600))
    train, test = next(iter(experiment.split("random", y, blocks, 4, 0)))
    assert set(blocks[train]) & set(blocks[test])


def test_the_last_digit_does_not_decide_a_tie():
    class Tied:
        classes_ = np.array([3, 7])

        def predict_proba(self, x):
            return np.array([[0.5, 0.5 + 1e-16 * 3], [0.5 + 1e-16 * 3, 0.5], [0.4, 0.6]])

    np.testing.assert_array_equal(experiment.predict(Tied(), None), [3, 3, 7])


def test_scores_by_hand():
    overall, macro, f1 = experiment.scores([[8, 2], [1, 9]])
    assert overall == pytest.approx(0.85)
    np.testing.assert_allclose(f1, [16 / 19, 18 / 21])
    assert macro == pytest.approx(f1.mean())


def test_each_seed_gives_different_block_folds():
    y, blocks = np.zeros(640, dtype=int), np.repeat(np.arange(64), 10)
    folds = [
        {frozenset(blocks[test]) for _, test in experiment.split("block", y, blocks, 5, seed)}
        for seed in (0, 1)
    ]
    assert folds[0] != folds[1]


def test_moran_i_tells_clusters_from_a_checkerboard():
    rows, cols = (a.ravel() for a in np.indices((8, 8)))
    assert experiment.moran_i(cols >= 4, rows, cols) > 0.5
    assert experiment.moran_i(cols % 2, rows, cols) < 0


def test_nearest_training_distance():
    xy = np.array([[0, 0], [3, 4], [100, 0]])
    assert experiment.nearest_training_distance(xy, [([0, 2], [1])]) == 5


def test_run_end_to_end(scene, tmp_path):
    outputs = []
    for name in ("a", "b"):
        assert cli.main(["run", "--data", str(scene), "--out", str(tmp_path / name), *FAST]) == 0
        outputs.append((tmp_path / name / "metrics.json").read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1], "the same seed must give the same numbers"
    metrics = json.loads(outputs[0])
    assert metrics["classes_used"] == [40, 50, 60, 80]
    assert "90" in metrics["class_share"]
    assert metrics["setups"]["block_terrain"]["overall_agreement"] > 0.8
    distance = metrics["median_distance_to_training_m"]
    assert distance["random"] < distance["block"]
    assert (tmp_path / "a" / "map.png").stat().st_size > 10_000

    hard = ["--block-px", "48", "--folds", "4"]
    assert cli.main(["run", "--data", str(scene), "--out", str(tmp_path / "q"), *FAST, *hard]) == 0
    quarters = json.loads((tmp_path / "q" / "metrics.json").read_text(encoding="utf-8"))
    assert quarters["setups"]["block_terrain"]["macro_f1_ci"] is None

    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{report.START}\nSTALE\n{report.END}\nafter\n", encoding="utf-8")
    files = [str(tmp_path / name / "metrics.json") for name in ("a", "q")]
    args = ["tables", "--main", files[0], "--quarters", files[1], "--readme", str(readme)]
    assert cli.main(args) == 0
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("before") and text.endswith("after\n") and "STALE" not in text
    assert "herbaceous wetland" in text


def test_too_few_blocks_is_an_error(scene):
    from assiut_landcover.features import load

    with pytest.raises(ValueError, match="fewer blocks"):
        experiment.run(load(scene), Experiment(block_px=96))


def test_readme_tables_match_the_saved_metrics():
    root = Path(__file__).parents[1]
    files = ("results/metrics.json", "results/quarters/metrics.json")
    both = [json.loads((root / f).read_text(encoding="utf-8")) for f in files]
    assert report.markdown(*both) in (root / "README.md").read_text(encoding="utf-8")
