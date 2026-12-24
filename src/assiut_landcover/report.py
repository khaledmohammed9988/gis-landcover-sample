"""Results table and map."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from .config import CLASSES

START, END = "<!-- results:start -->", "<!-- results:end -->"
LABELS = {
    "random_terrain": ("Random pixels", "Spectral + terrain"),
    "random_spectral": ("Random pixels", "Spectral only"),
    "block_terrain": ("Geographic blocks", "Spectral + terrain"),
    "block_spectral": ("Geographic blocks", "Spectral only"),
    "block_coordinates": ("Geographic blocks", "Spectral + coordinates (control)"),
}
DIFFERENCES = {
    "random_minus_block_with_terrain": "Random split minus geographic split (with terrain)",
    "terrain_minus_spectral_random": "Adding terrain, random split",
    "terrain_minus_spectral_block": "Adding terrain, geographic split",
    "coordinates_minus_spectral_block": "Adding coordinates only, geographic split",
}


def _ci(value, bounds, sign=""):
    return f"{value:{sign}.3f} ({bounds[0]:{sign}.3f} to {bounds[1]:{sign}.3f})"


def _block_km(metrics):
    return f"{metrics['settings']['block_px'] * 10 / 1000:.3g} km"


def markdown(metrics, quarters):
    """The results block of the README, from the main run and the quarters run."""
    lines = [
        "| Test split | Features | Agreement with WorldCover (95% interval) | Macro F1 (95% interval) |",
        "|---|---|---|---|",
    ]
    for name, (split, features) in LABELS.items():
        row = metrics["setups"][name]
        lines.append(
            f"| {split} | {features} "
            f"| {_ci(row['overall_agreement'], row['overall_agreement_ci'])} "
            f"| {_ci(row['macro_f1'], row['macro_f1_ci'])} |"
        )
    lines += [
        "",
        f"| Difference in macro F1 | {_block_km(metrics)} blocks (95% interval) "
        f"| {_block_km(quarters)} quarters (one cut) |",
        "|---|---|---|",
    ]
    for key, title in DIFFERENCES.items():
        main, hard = metrics["differences"][key], quarters["differences"][key]
        lines.append(
            f"| {title} | {_ci(main['macro_f1'], main['macro_f1_ci'], '+')} | {hard['macro_f1']:+.3f} |"
        )

    used = [str(c) for c in metrics["classes_used"]]
    columns = ("random_terrain", "block_terrain", "block_spectral")
    lines += [
        "",
        "| Class | Share of area | F1, random, with terrain | F1, blocks, with terrain "
        "| F1, blocks, spectral only |",
        "|---|---|---|---|---|",
    ]
    for code in used:
        f1 = " | ".join(f"{metrics['setups'][c]['f1_per_class'][code]:.3f}" for c in columns)
        lines.append(f"| {CLASSES[int(code)][0]} | {metrics['class_share'][code]:.1%} | {f1} |")

    settings, distance = metrics["settings"], metrics["median_distance_to_training_m"]
    dropped = [
        f"{CLASSES[int(c)][0].lower()} ({s:.2%})"
        for c, s in metrics["class_share"].items() if c not in used
    ]
    note = (
        f"{metrics['n_samples']:,} sampled pixels, {settings['folds']} folds, "
        f"{settings['repeats']} repeats, {metrics['n_blocks']} blocks. "
        f"Median distance from a test pixel to the nearest training pixel: {distance['random']:.0f} m "
        f"in the random split, {distance['block']:.0f} m with blocks, "
        f"{quarters['median_distance_to_training_m']['block']:.0f} m with quarters. "
        "Moran's I of the agreement per block: "
        f"{metrics['block_agreement_moran_i']:.2f}. The quarters have no interval, because "
        f"{quarters['n_blocks']} areas are too few for one."
    )
    if dropped:
        note += " Left out as too rare: " + ", ".join(dropped) + "."
    return "\n".join([*lines, "", note])


def update_readme(path, block):
    """Replace the text between the two markers."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    text, count = pattern.subn(lambda _: f"{START}\n{block}\n{END}", text)
    if count != 1:
        raise ValueError(f"{path} needs one pair of result markers")
    path.write_text(text, encoding="utf-8", newline="\n")


def _paint(codes):
    image = np.ones((*codes.shape, 3), dtype="float32")
    for code, (_, colour) in CLASSES.items():
        image[codes == code] = to_rgb(colour)
    return image


def draw_map(data, prediction, metrics, path):
    """Reference, out-of-fold prediction and disagreement on one page."""
    used = metrics["classes_used"]
    reference = np.where(np.isin(data.labels, used) & data.valid, data.labels, 0)
    wrong = (prediction != reference) & (reference > 0)
    disagreement = np.full((*wrong.shape, 3), 0.94, dtype="float32")
    disagreement[wrong] = to_rgb("#b2182b")

    t = data.transform
    height, width = data.labels.shape
    extent = [v / 1000 for v in (t.c, t.c + width * t.a, t.f + height * t.e, t.f)]
    figure, axes = plt.subplots(1, 3, figsize=(15, 6.3), sharey=True)
    panels = (
        ("ESA WorldCover 2021 (reference)", _paint(reference)),
        ("Random Forest, block hold-out", _paint(prediction)),
        ("Where the two disagree", disagreement),
    )
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(image, extent=extent, interpolation="antialiased")
        axis.set_title(title, fontsize=12, loc="left")
        axis.set_xlabel("Easting (km)")
        axis.tick_params(labelsize=8)
    axes[0].set_ylabel("Northing (km)")

    span = extent[1] - extent[0]
    bar = 5 if span > 10 else span / 4
    x0, y0 = extent[0] + 0.05 * span, extent[2] + 0.05 * span
    axes[2].plot([x0, x0 + bar], [y0, y0], color="black", linewidth=3, solid_capstyle="butt")
    axes[2].text(x0 + bar / 2, y0 + 0.015 * span, f"{bar:g} km", ha="center", va="bottom", fontsize=9)
    axes[2].annotate(
        "N", xy=(0.94, 0.97), xytext=(0.94, 0.86), xycoords="axes fraction", ha="center",
        fontsize=11, bbox={"facecolor": "#f0f0f0", "edgecolor": "none", "pad": 1.5},
        arrowprops={"arrowstyle": "-|>", "color": "black"},
    )
    handles = [Patch(facecolor=CLASSES[c][1], edgecolor="#777", label=CLASSES[c][0]) for c in used]
    handles.append(Patch(facecolor="#b2182b", edgecolor="#777", label="Disagreement"))
    if (reference == 0).any():
        handles.append(Patch(facecolor="white", edgecolor="#777", label="Not used"))
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                  bbox_to_anchor=(0.5, 0.055), fontsize=10)
    figure.text(
        0.5, 0.012,
        "UTM zone 36N. © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) "
        "processed by ESA WorldCover consortium.\nElevation: Copernicus DEM GLO-30.",
        ha="center", fontsize=8, color="#444",
    )
    figure.subplots_adjust(left=0.05, right=0.99, top=0.94, bottom=0.19, wspace=0.04)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def write(data, prediction, metrics, out_dir):
    """Write the metrics and the map."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    draw_map(data, prediction, metrics, out_dir / "map.png")
