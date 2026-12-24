"""Random against geographic hold-out, with and without terrain features.

The model with coordinates is a control. It shows how much a score can gain
from knowing where a pixel is, without knowing anything about the ground.
"""

from dataclasses import asdict

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold

SETUPS = {
    "random_terrain": ("random", "terrain"),
    "random_spectral": ("random", "spectral"),
    "block_terrain": ("block", "terrain"),
    "block_spectral": ("block", "spectral"),
    "block_coordinates": ("block", "coordinates"),
}
MIN_BLOCKS = 20  # with fewer blocks a bootstrap interval means nothing


def block_ids(shape, block_px):
    """Number the square blocks of a grid, row by row."""
    rows, cols = np.indices(shape) // block_px
    return rows * (cols.max() + 1) + cols


def split(kind, y, blocks, folds, seed):
    """Yield train and test positions.

    ``random`` shuffles single pixels, so training pixels surround every test
    pixel. ``block`` keeps whole blocks on one side only, and each seed gives
    a different set of folds.
    """
    if kind == "random":
        return StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y)
    if kind == "block":
        return GroupKFold(folds, shuffle=True, random_state=seed).split(y, y, blocks)
    raise ValueError(f"unknown split: {kind}")


def make_model(cfg, seed):
    return RandomForestClassifier(
        n_estimators=cfg.trees, min_samples_leaf=cfg.min_leaf, max_features="sqrt",
        class_weight="balanced", n_jobs=-1, random_state=seed,
    )


def predict(model, x):
    """Most probable class, with ties going to the lowest code.

    The forest adds up its trees in several threads, so the last digit of a
    probability changes from run to run. Rounding stops that digit from
    deciding a tie, and the same seed then gives the same numbers.
    """
    return model.classes_[model.predict_proba(x).round(9).argmax(1)]


def scores(confusion):
    """Overall agreement, macro F1 and per-class F1 from (..., k, k) counts."""
    confusion = np.asarray(confusion, dtype="float64")
    hit = np.diagonal(confusion, axis1=-2, axis2=-1)
    total = confusion.sum(-1) + confusion.sum(-2)
    # A class absent from a bootstrap draw gives no F1 and is left out of its mean.
    f1 = np.divide(2 * hit, total, out=np.full(hit.shape, np.nan), where=total > 0)
    return hit.sum(-1) / confusion.sum((-2, -1)), np.nanmean(f1, axis=-1), f1


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def nearest_training_distance(xy, folds):
    """Median distance in metres from a test pixel to its nearest training pixel."""
    return float(np.median(np.concatenate(
        [cKDTree(xy[train]).query(xy[test])[0] for train, test in folds]
    )))


def moran_i(values, rows, cols):
    """Moran's I of block values, with the eight surrounding blocks as neighbours."""
    values = np.asarray(values, dtype="float64") - np.mean(values)
    gap = np.maximum(np.abs(np.subtract.outer(rows, rows)), np.abs(np.subtract.outer(cols, cols)))
    near = gap == 1
    if not values.any():
        return None  # undefined when every block has the same value
    return float(values @ near @ values / near.sum() * len(values) / (values @ values))


def run(data, cfg):
    """Cross-validate the four setups and predict the map out of fold."""
    if len(np.unique(block_ids(data.labels.shape, cfg.block_px))) < cfg.folds:
        raise ValueError("fewer blocks than folds: use a smaller block")
    codes, counts = np.unique(data.labels[data.valid], return_counts=True)
    share = counts / counts.sum()
    kept = codes[share >= cfg.min_class_share]
    usable = data.valid & np.isin(data.labels, kept)

    rng = np.random.default_rng(cfg.seed)
    pool = np.flatnonzero(usable)
    picked = np.sort(rng.choice(pool, min(cfg.n_samples, pool.size), replace=False))
    x = data.features.reshape(len(data.names), -1)[:, picked].T
    y = np.searchsorted(kept, data.labels.ravel()[picked])
    all_blocks = block_ids(data.labels.shape, cfg.block_px)
    blocks = all_blocks.ravel()[picked]
    block_list, block_pos = np.unique(blocks, return_inverse=True)

    k = len(kept)
    confusion = {n: np.zeros((len(block_list), k, k)) for n in SETUPS}
    prediction = np.zeros(data.labels.shape, dtype="uint8")
    for repeat in range(cfg.repeats):
        seed = cfg.seed + repeat
        for name, (kind, extra) in SETUPS.items():
            use = data.index_of(extra)
            for train, test in split(kind, y, blocks, cfg.folds, seed):
                model = make_model(cfg, seed).fit(x[train][:, use], y[train])
                guess = predict(model, x[test][:, use])
                np.add.at(confusion[name], (block_pos[test], y[test], guess), 1)
                if repeat == 0 and name == "block_terrain":
                    # Every map pixel is predicted by the model that never saw its block.
                    held = np.isin(all_blocks, np.unique(blocks[test])) & usable
                    out = predict(model, data.features[:, held][use].T)
                    prediction[held] = kept[out]
            print(f"repeat {repeat + 1}/{cfg.repeats}: {name} done", flush=True)

    # Neighbouring pixels are not independent, so the bootstrap draws blocks.
    # All setups share the same draws, which makes the differences paired.
    draws = rng.integers(0, len(block_list), (cfg.n_boot, len(block_list)))
    weights = np.stack([np.bincount(d, minlength=len(block_list)) for d in draws])
    enough = len(block_list) >= MIN_BLOCKS
    results, boot = {}, {}
    for name, matrix in confusion.items():
        overall, macro, f1 = scores(matrix.sum(0))
        boot[name] = scores(np.einsum("db,bij->dij", weights, matrix))[:2]
        results[name] = {
            "split": SETUPS[name][0],
            "features": SETUPS[name][1],
            "overall_agreement": float(overall),
            "overall_agreement_ci": interval(boot[name][0]) if enough else None,
            "macro_f1": float(macro),
            "macro_f1_ci": interval(boot[name][1]) if enough else None,
            "f1_per_class": {str(c): float(v) for c, v in zip(kept, f1)},
            "confusion": (matrix.sum(0) / cfg.repeats).round(2).tolist(),
        }

    per_block = confusion["block_terrain"]
    agreement = np.trace(per_block, axis1=1, axis2=2) / per_block.sum((1, 2))
    across = int(all_blocks[0].max()) + 1
    xy = np.column_stack([picked % data.labels.shape[1], picked // data.labels.shape[1]])
    distance = {
        kind: abs(data.transform.a)
        * nearest_training_distance(xy, split(kind, y, blocks, cfg.folds, cfg.seed))
        for kind in ("random", "block")
    }

    def difference(a, b):
        return {
            "macro_f1": results[a]["macro_f1"] - results[b]["macro_f1"],
            "macro_f1_ci": interval(boot[a][1] - boot[b][1]) if enough else None,
        }

    return {
        "settings": asdict(cfg),
        "features": list(data.names),
        "pixels": int(data.labels.size),
        "valid_share": float(data.valid.mean()),
        "n_samples": int(picked.size),
        "n_blocks": int(len(block_list)),
        "median_distance_to_training_m": distance,
        "block_agreement_moran_i": moran_i(agreement, block_list // across, block_list % across)
        if enough else None,
        "class_share": {str(c): float(s) for c, s in zip(codes, share)},
        "classes_used": [int(c) for c in kept],
        "setups": results,
        "differences": {
            "random_minus_block_with_terrain": difference("random_terrain", "block_terrain"),
            "terrain_minus_spectral_random": difference("random_terrain", "random_spectral"),
            "terrain_minus_spectral_block": difference("block_terrain", "block_spectral"),
            "coordinates_minus_spectral_block": difference("block_coordinates", "block_spectral"),
        },
    }, prediction
