"""YOLO dataset oversampling via uniform-distribution resampling.

Algorithm
---------
1. Scan all training label files to build the object-level population.
2. Draw a random sample (with replacement) from that population.
   Sample size: n = min(N, max(50*K, 1000))
   - 50 expected observations per class satisfies the CLT requirement
     for stable proportion estimates (conservative threshold vs. the
     common rule-of-thumb of 30).
   - The floor of 1000 prevents degenerate estimates on tiny datasets.
   - Capping at N avoids sampling beyond the population.
3. Count class frequencies in the sample and compute inverse-frequency
   weights so that the resampled distribution is uniform:
       w[k] = max_sample_count / sample_count[k]
4. Assign each image a weight = max(w[k] for classes k in image).
5. Sample images WITH REPLACEMENT using these weights (random.choices)
   to create a new training list of the same length as the original.
   Duplicate draws are written as <stem>_rs{k}.<ext>.
"""

import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import yaml

from constants import _IMG_EXTS


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_class_names(data_yaml_path: str) -> dict[int, str]:
    """Read the names field from data.yaml. Returns {id: name}."""
    with open(data_yaml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", {})
    if isinstance(names, list):
        return {i: n for i, n in enumerate(names)}
    return {int(k): v for k, v in names.items()}


# ---------------------------------------------------------------------------
# Internal I/O helpers
# ---------------------------------------------------------------------------

def _resolve_train_images(data_cfg: dict) -> list[Path]:
    root = Path(data_cfg["path"])
    train = data_cfg.get("train", "")
    if isinstance(train, list):
        paths: list[Path] = []
        for t in train:
            paths.extend(_resolve_single_train(root, t))
        return paths
    return _resolve_single_train(root, train)


def _resolve_single_train(root: Path, train: str) -> list[Path]:
    candidate = root / train
    # Accept both "train" and "train.txt"
    if candidate.suffix not in {".txt"} and (candidate.with_suffix(".txt")).exists():
        candidate = candidate.with_suffix(".txt")
    if candidate.suffix == ".txt" and candidate.exists():
        imgs: list[Path] = []
        with open(candidate, encoding="utf-8") as f:
            for line in f:
                p = line.strip()
                if not p:
                    continue
                path = Path(p) if Path(p).is_absolute() else root / p
                if path.exists():
                    imgs.append(path)
        return imgs
    if candidate.is_dir():
        return [f for f in candidate.rglob("*") if f.suffix.lower() in _IMG_EXTS]
    return []


def _label_for_image(img_path: Path) -> Optional[Path]:
    """Locate the YOLO label file for an image (images/ → labels/ convention)."""
    parts = img_path.parts
    if "images" in parts:
        idx = len(parts) - 1 - list(reversed(parts)).index("images")
        lbl = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
        if lbl.exists():
            return lbl
    lbl = img_path.with_suffix(".txt")
    return lbl if lbl.exists() else None


def _read_classes(label_path: Path) -> list[int]:
    """Return all class IDs (with repetition) from a label file."""
    classes: list[int] = []
    try:
        with open(label_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    classes.append(int(parts[0]))
    except (ValueError, OSError):
        pass
    return classes


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def _iqr_max_weight(raw_weights: list[float]) -> tuple[float, str]:
    """Compute a Tukey-fence ceiling from the raw weight distribution.

    Returns (ceiling, label_for_report).
    """
    q1, q3 = float(np.percentile(raw_weights, 25)), float(np.percentile(raw_weights, 75))
    iqr = q3 - q1
    ceiling = max(q3 + 1.5 * iqr, 1.0)
    return ceiling, f"{ceiling:.2f} (auto IQR · Q3={q3:.2f}, IQR={iqr:.2f})"


def _compute_weights(
    class_counts: dict[int, int],
    seed: int,
    max_weight: float | None = None,
) -> tuple[dict[int, float], str]:
    """Draw an object-level sample and compute inverse-frequency weights.

    Parameters
    ----------
    max_weight : hard ceiling for any single class weight.
                 Pass None to derive automatically via IQR (Tukey fence).

    Returns
    -------
    weights : {class_id: float}  — multiplier >= 1.0 for each class
    report  : human-readable summary of the computation
    """
    N = sum(class_counts.values())
    K = len(class_counts)

    # Sample size: CLT-motivated (50 expected obs/class), floor 1000, cap N
    n = min(N, max(50 * K, 1_000))

    # Population list and random sample with replacement
    population = [cls for cls, cnt in class_counts.items() for _ in range(cnt)]
    rng = random.Random(seed)
    sample = rng.choices(population, k=n)
    sample_counts = Counter(sample)

    # Classes absent from sample (edge case: n << N and class is very rare)
    for cls, cnt in class_counts.items():
        if cls not in sample_counts:
            # Estimate count proportionally
            sample_counts[cls] = max(1, round(cnt / N * n))

    target = max(sample_counts.values())
    raw_weights = [target / cnt for cnt in sample_counts.values()]

    if max_weight is None:
        max_weight, cap_label = _iqr_max_weight(raw_weights)
    else:
        cap_label = str(max_weight)

    weights = {
        cls: min(target / cnt, max_weight)
        for cls, cnt in sample_counts.items()
    }
    clipped = [cls for cls, cnt in sample_counts.items()
               if target / cnt > max_weight]

    # Build report table
    lines = [
        f"Population  : {N} objects across {K} classes",
        f"Sample size : n = min({N}, max(50×{K}, 1000)) = {n}",
        f"Weight cap  : {cap_label} "
        f"({'no classes clipped' if not clipped else f'{len(clipped)} class(es) clipped'})",
        "",
        f"  {'Class':<28} {'Pop':>8} {'Sample':>8} {'Weight':>7}",
        "  " + "-" * 56,
    ]
    for cls in sorted(sample_counts):
        clipped_mark = " *" if cls in clipped else ""
        lines.append(
            f"  {cls:<28} {class_counts.get(cls, 0):>8}"
            f" {sample_counts[cls]:>8} {weights[cls]:>7.2f}{clipped_mark}"
        )

    return weights, "\n".join(lines)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_class_distribution(
    orig_counts: dict[int, int],
    class_weights: dict[int, float],
    resampled_counts: dict[int, int],
    id_to_name: dict[int, str],
    save_path: str | Path,
) -> None:
    """Save a 1×2 subplot figure comparing original and resampled distributions.

    Left  — bar chart of original object counts per class
            + weight line on a secondary y-axis (twin-x).
    Right — bar chart of resampled object counts per class.
    """
    cls_ids = sorted(orig_counts.keys())
    labels = [id_to_name.get(c, str(c)) for c in cls_ids]
    n_cls = len(cls_ids)

    orig_vals = np.array([orig_counts[c] for c in cls_ids], dtype=float)
    weight_vals = np.array([class_weights.get(c, 1.0) for c in cls_ids], dtype=float)
    resamp_vals = np.array([resampled_counts.get(c, 0) for c in cls_ids], dtype=float)

    x = np.arange(n_cls)
    tick_fs = max(5, 9 - n_cls // 20)   # shrink font for many classes
    fig_w = max(16, n_cls * 0.35)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(fig_w, 7))

    # ── Left: count bar + weight line ─────────────────────────────────────
    clr_bar  = "#4C72B0"
    clr_line = "#DD8452"

    ax_l.bar(x, orig_vals, color=clr_bar, alpha=0.75, label="Object count")
    ax_l.set_ylabel("Object count", color=clr_bar)
    ax_l.tick_params(axis="y", labelcolor=clr_bar)

    ax_w = ax_l.twinx()
    ax_w.plot(x, weight_vals, color=clr_line, linewidth=1.5,
              marker="o", markersize=3, label="Weight")
    ax_w.set_ylabel("Oversample weight", color=clr_line)
    ax_w.tick_params(axis="y", labelcolor=clr_line)

    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_w.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(labels, rotation=90, fontsize=tick_fs)
    ax_l.set_xlabel("Class")
    ax_l.set_title("Original dataset — class count & oversample weight")

    # ── Right: original (background) + resampled (foreground) overlapped ──
    clr_orig   = "#4C72B0"
    clr_resamp = "#55A868"

    bar_w = 0.6
    ax_r.bar(x, orig_vals,   width=bar_w, color=clr_orig,   alpha=0.45, label="Original")
    ax_r.bar(x, resamp_vals, width=bar_w, color=clr_resamp, alpha=0.75, label="Resampled")
    ax_r.set_ylabel("Object count")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(labels, rotation=90, fontsize=tick_fs)
    ax_r.set_xlabel("Class")
    ax_r.set_title("Original vs Resampled — class count")
    ax_r.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze_oversample(
    data_yaml_path: str,
    seed: int = 42,
    plot_path: str | None = None,
    max_weight: float | None = None,
) -> tuple[list[list], str]:
    """Run a dry-run and return structured results for UI display.

    Returns
    -------
    rows   : [[class_name, orig_count, resampled_count, diff], ...]
             counts are at the object (annotation) level.
    report : human-readable text summary
    """
    with open(data_yaml_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    id_to_name = load_class_names(data_yaml_path)

    img_paths = _resolve_train_images(data_cfg)
    if not img_paths:
        return [], "❌ No images found. Check the train path in data.yaml."

    class_counts: dict[int, int] = {}
    img_classes: dict[Path, list[int]] = {}
    for img in img_paths:
        lbl = _label_for_image(img)
        classes = _read_classes(lbl) if lbl else []
        img_classes[img] = classes
        for c in classes:
            class_counts[c] = class_counts.get(c, 0) + 1

    if not class_counts:
        return [], "❌ No annotated objects found."

    class_weights, report = _compute_weights(class_counts, seed, max_weight)

    def _img_weight(img: Path) -> float:
        cls_list = img_classes[img]
        return max((class_weights.get(c, 1.0) for c in cls_list), default=1.0)

    weights_list = [_img_weight(img) for img in img_paths]
    rng = random.Random(seed)
    selected = rng.choices(img_paths, weights=weights_list, k=len(img_paths))

    resampled_counts: dict[int, int] = {}
    for img in selected:
        for c in img_classes[img]:
            resampled_counts[c] = resampled_counts.get(c, 0) + 1

    report += (
        f"\n\nImage-level resampling"
        f"\n  Original images : {len(img_paths)}"
        f"\n  Target size     : {len(img_paths)} (same as original)"
    )
    for cls_id, name in sorted(id_to_name.items(), reverse=True):
        report = report.replace(f"  {cls_id:<28}", f"  {name:<28}")

    if plot_path is not None:
        plot_class_distribution(
            class_counts, class_weights, resampled_counts, id_to_name, plot_path
        )

    rows = [
        [
            id_to_name.get(cls_id, str(cls_id)),
            class_counts.get(cls_id, 0),
            resampled_counts.get(cls_id, 0),
            resampled_counts.get(cls_id, 0) - class_counts.get(cls_id, 0),
        ]
        for cls_id in sorted(class_counts.keys())
    ]
    return rows, report


def plan_oversample(
    data_yaml_path: str,
    seed: int = 42,
    plot_path: str | None = None,
    max_weight: float | None = None,
) -> tuple[list[str], str]:
    """Dry-run: return file names that would be written, without copying.

    Parameters
    ----------
    plot_path : if given, save the distribution subplot figure to this path.

    Returns
    -------
    added_names : list of new image file names (stem+ext only)
    report      : weight computation summary
    """
    with open(data_yaml_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    id_to_name = load_class_names(data_yaml_path)

    img_paths = _resolve_train_images(data_cfg)
    if not img_paths:
        return [], "❌ No images found. Check the train path in data.yaml."

    # Build population counts and per-image class lists
    class_counts: dict[int, int] = {}
    img_classes: dict[Path, list[int]] = {}
    for img in img_paths:
        lbl = _label_for_image(img)
        classes = _read_classes(lbl) if lbl else []
        img_classes[img] = classes
        for c in classes:
            class_counts[c] = class_counts.get(c, 0) + 1

    if not class_counts:
        return [], "❌ No annotated objects found."

    class_weights, report = _compute_weights(class_counts, seed, max_weight)

    # Per-image weight = max class weight
    def _img_weight(img: Path) -> float:
        cls_list = img_classes[img]
        return max((class_weights.get(c, 1.0) for c in cls_list), default=1.0)

    weights_list = [_img_weight(img) for img in img_paths]
    N_target = len(img_paths)
    rng = random.Random(seed)
    selected = rng.choices(img_paths, weights=weights_list, k=N_target)

    # Collect names of extra copies and resampled class counts
    seen: dict[Path, int] = {}
    added: list[str] = []
    resampled_counts: dict[int, int] = {}
    for img in selected:
        count = seen.get(img, 0)
        if count > 0:
            added.append(f"{img.stem}_rs{count}{img.suffix}")
        seen[img] = count + 1
        for c in img_classes[img]:
            resampled_counts[c] = resampled_counts.get(c, 0) + 1

    # Append sampling summary to report
    report += (
        f"\n\nImage-level resampling"
        f"\n  Original images : {len(img_paths)}"
        f"\n  Target size     : {N_target} (same as original)"
        f"\n  Extra copies    : {len(added)}"
    )

    # Replace class IDs with names in report
    for cls_id, name in sorted(id_to_name.items(), reverse=True):
        report = report.replace(f"  {cls_id:<28}", f"  {name:<28}")

    if plot_path is not None:
        plot_class_distribution(
            class_counts, class_weights, resampled_counts, id_to_name, plot_path
        )

    return added, report


def run_oversample(
    data_yaml_path: str,
    output_dir: str,
    seed: int = 42,
    plot_path: str | None = None,
    max_weight: float | None = None,
) -> tuple[str, str]:
    """Create a resampled, class-balanced dataset.

    Samples images WITH REPLACEMENT using inverse-frequency weights so
    that the resulting class distribution is approximately uniform.
    The output dataset has the same number of images as the original.

    Returns
    -------
    new_yaml_path : path to the generated data.yaml
    report        : human-readable summary
    """
    with open(data_yaml_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    id_to_name = load_class_names(data_yaml_path)

    img_paths = _resolve_train_images(data_cfg)
    if not img_paths:
        return data_yaml_path, "❌ No images found. Check the train path in data.yaml."

    # Build population counts and per-image class lists
    class_counts: dict[int, int] = {}
    img_classes: dict[Path, list[int]] = {}
    for img in img_paths:
        lbl = _label_for_image(img)
        classes = _read_classes(lbl) if lbl else []
        img_classes[img] = classes
        for c in classes:
            class_counts[c] = class_counts.get(c, 0) + 1

    if not class_counts:
        return data_yaml_path, "❌ No annotated objects found."

    class_weights, report = _compute_weights(class_counts, seed, max_weight)

    def _img_weight(img: Path) -> float:
        cls_list = img_classes[img]
        return max((class_weights.get(c, 1.0) for c in cls_list), default=1.0)

    weights_list = [_img_weight(img) for img in img_paths]
    N_target = len(img_paths)
    rng = random.Random(seed)
    selected = rng.choices(img_paths, weights=weights_list, k=N_target)

    # Write new dataset
    out_root = Path(output_dir)
    out_img_dir = out_root / "images" / "train"
    out_lbl_dir = out_root / "labels" / "train"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    seen: dict[Path, int] = {}
    train_list: list[str] = []
    resampled_counts: dict[int, int] = {}

    for img in selected:
        count = seen.get(img, 0)
        if count == 0:
            out_name = img.name
        else:
            out_name = f"{img.stem}_rs{count}{img.suffix}"

        out_img = out_img_dir / out_name
        shutil.copy2(img, out_img)
        train_list.append(str(out_img))

        lbl = _label_for_image(img)
        if lbl:
            out_lbl = out_lbl_dir / (Path(out_name).stem + ".txt")
            shutil.copy2(lbl, out_lbl)

        seen[img] = count + 1
        for c in img_classes[img]:
            resampled_counts[c] = resampled_counts.get(c, 0) + 1

    # Write train.txt
    train_txt = out_root / "train.txt"
    with open(train_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(train_list) + "\n")

    # Write new data.yaml
    new_cfg = dict(data_cfg)
    new_cfg["path"] = str(out_root.resolve())
    new_cfg["train"] = "train.txt"
    new_yaml = out_root / "data.yaml"
    with open(new_yaml, "w", encoding="utf-8") as f:
        yaml.dump(new_cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    extra_copies = sum(v - 1 for v in seen.values() if v > 1)
    report += (
        f"\n\nImage-level resampling"
        f"\n  Original images : {len(img_paths)}"
        f"\n  Target size     : {N_target}"
        f"\n  Extra copies    : {extra_copies}"
        f"\n\n✅ Saved to: {new_yaml}"
    )

    # Replace class IDs with names in report
    for cls_id, name in sorted(id_to_name.items(), reverse=True):
        report = report.replace(f"  {cls_id:<28}", f"  {name:<28}")

    if plot_path is not None:
        plot_class_distribution(
            class_counts, class_weights, resampled_counts, id_to_name, plot_path
        )

    return str(new_yaml), report
