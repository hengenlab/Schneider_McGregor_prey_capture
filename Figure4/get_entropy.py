import os
import re
from collections import defaultdict
from glob import glob

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NOISE_CUTOFF = 1
import os
folder = os.path.dirname(os.path.abspath(__file__))
TRIAL_DIR = os.path.join(folder, "trial")
PLOT_DIR = os.path.join(folder, "trial_plots")
POLYGON_PATH = os.path.join(folder, "polygon.pkl")

import ast

def load_polygon(path):
    df = pd.read_pickle(path)
    if isinstance(df.columns, pd.MultiIndex):
        return df
    new_cols = []
    for c in df.columns:
        parsed = c
        if isinstance(c, str) and c.startswith("(") and c.endswith(")"):
            try:
                candidate = ast.literal_eval(c)
                if isinstance(candidate, tuple):
                    parsed = candidate
            except (ValueError, SyntaxError):
                pass
        if not isinstance(parsed, tuple):
            parsed = (parsed,)
        new_cols.append(parsed)
    df.columns = pd.MultiIndex.from_tuples(new_cols)
    return df


def entropy(values):
    if len(values) == 0:
        return np.nan, np.full(27, np.nan, dtype=float)

    counts = np.bincount(values, minlength=27)
    probs = counts / len(values)
    entropy_probs = probs[probs > 0]
    return -np.sum(entropy_probs * np.log(entropy_probs)), probs


def remove_short_runs(arr):
    if len(arr) == 0:
        return arr

    run_starts = np.r_[0, np.flatnonzero(arr[1:] != arr[:-1]) + 1]
    run_ends = np.r_[run_starts[1:], len(arr)]
    run_lengths = run_ends - run_starts

    mask = np.zeros(len(arr), dtype=bool)
    for start, end, length in zip(run_starts, run_ends, run_lengths):
        if length >= NOISE_CUTOFF:
            mask[start:end] = True

    return arr[mask]


def decode(i, simple=False):
    mapping = {
        0: "ltube",
        1: "ppball",
        2: "pvccap",
    }
    if simple:
        mapping = {
            0: "L",
            1: "P",
            2: "V",
        }
    return (mapping[i // 9], mapping[(i % 9) // 3], mapping[i % 3])


def triplets(lists, shuffle=False):
    all_triplets = []
    encoded_triplets = []

    for arr in lists:
        arr = np.asarray(arr).copy()

        arr = arr[arr != 3]
        if arr.shape[0] < 3:
            continue

        arr = arr[np.insert(arr[1:] != arr[:-1], 0, True)]

        if shuffle:
            np.random.shuffle(arr)

        if arr.shape[0] < 3:
            continue

        triplet = np.lib.stride_tricks.sliding_window_view(arr, 3)
        all_triplets.extend(triplet)
        triplet = triplet.copy()
        triplet = triplet[:, 0] * 9 + triplet[:, 1] * 3 + triplet[:, 2]
        encoded_triplets.extend(triplet)

    return np.array(all_triplets, dtype=int), np.array(encoded_triplets, dtype=int)


def sanitize_day_label(value):
    if value is None:
        return "unknown"

    try:
        if np.isnan(value):
            return "unknown"
    except TypeError:
        pass

    text = str(value).strip()
    if text == "":
        return "unknown"

    match = re.search(r"(\d{8})", text)
    if match is not None:
        return match.group(1)

    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"[^A-Za-z0-9-]+", "-", text)
    text = text.strip("-")
    return text or "unknown"


def day_from_video_filename(video_name):
    match = re.search(r"(\d{8})", str(video_name))
    if match is not None:
        return match.group(1)
    return "unknown"


def find_day_column(df):
    day_like = []
    for col in df.columns:
        col_text = " ".join(str(part).lower() for part in col)
        if "day" in col_text or "date" in col_text:
            day_like.append(col)

    basic_info_cols = [col for col in day_like if col[0] == "basic_info"]
    if basic_info_cols:
        return basic_info_cols[0]
    if day_like:
        return day_like[0]
    return None


def resolve_day_label(data_trial_raw, day_col=None):
    if day_col is not None:
        values = data_trial_raw[day_col].dropna().unique()
        if len(values) > 0:
            return sanitize_day_label(values[0])

    video_col = ("basic_info", "striped_video_fn")
    if video_col in data_trial_raw.columns and data_trial_raw.shape[0] > 0:
        return day_from_video_filename(data_trial_raw[video_col].iloc[0])

    return "unknown"


def parse_trial_value(value):
    try:
        numeric = float(value)
        if numeric.is_integer():
            return int(numeric)
        return numeric
    except (TypeError, ValueError):
        return value


def parse_prediction_filename(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_", 2)
    if len(parts) not in {2, 3}:
        return None

    try:
        animal = int(parts[0])
    except ValueError:
        return None

    day = sanitize_day_label(parts[2]) if len(parts) == 3 else None

    return {
        "animal": animal,
        "trial": parse_trial_value(parts[1]),
        "day": day,
        "path": path,
    }


def build_trial_day_lookup(animals=None):
    import pandas as pd

    df = load_polygon(POLYGON_PATH)
    if animals is not None:
        df = df[df[("basic_info", "animal")].isin(animals)]

    day_col = find_day_column(df)
    lookup = {}

    for animal in sorted(df[("basic_info", "animal")].unique()):
        df_animal = df[df[("basic_info", "animal")] == animal]
        for trial in sorted(df_animal[("basic_info", "total_trial")].unique()):
            trial_df = df_animal[df_animal[("basic_info", "total_trial")] == trial]
            lookup[(int(animal), parse_trial_value(trial))] = resolve_day_label(
                trial_df,
                day_col=day_col,
            )

    return lookup


def group_predictions_by_animal_day(animals=None):
    grouped = defaultdict(list)
    pending_day_lookup = []

    for path in glob(os.path.join(TRIAL_DIR, "*.npy")):
        meta = parse_prediction_filename(path)
        if meta is None:
            continue
        if animals is not None and meta["animal"] not in animals:
            continue
        if meta["day"] is None:
            pending_day_lookup.append(meta)
            continue
        grouped[(meta["animal"], meta["day"])].append(meta)

    if pending_day_lookup:
        trial_day_lookup = build_trial_day_lookup(animals=animals)
        for meta in pending_day_lookup:
            meta["day"] = trial_day_lookup.get(
                (meta["animal"], meta["trial"]),
                "unknown",
            )
            grouped[(meta["animal"], meta["day"])].append(meta)

    groups = []
    for (animal, day), items in sorted(grouped.items()):
        items = sorted(items, key=lambda item: item["trial"])
        groups.append(
            {
                "animal": animal,
                "day": day,
                "label": f"Animal {animal} Day {day}",
                "short_label": f"A{animal}-D{day}",
                "sequences": [np.load(item["path"]) for item in items],
            }
        )

    return groups


def group_observed_by_animal_day(animals=None):
    import pandas as pd

    df = load_polygon(POLYGON_PATH)
    if animals is not None:
        df = df[df[("basic_info", "animal")].isin(animals)]

    day_col = find_day_column(df)
    mapping = {
        "platform": 2,
        "s_tube": 3,
        "pp_ball1": 1,
        "pp_ball2": 1,
        "l_tube": 0,
        None: 3,
    }

    grouped = defaultdict(list)

    for animal in sorted(df[("basic_info", "animal")].unique()):
        df_animal = df[df[("basic_info", "animal")] == animal]
        for trial in sorted(df_animal[("basic_info", "total_trial")].unique()):
            trial_df = df_animal[df_animal[("basic_info", "total_trial")] == trial]
            day = resolve_day_label(trial_df, day_col=day_col)
            arr = trial_df[("distance2box", "mice_closest_obj")].values
            arr = [mapping.get(x, 3) if not pd.isna(x) else 3 for x in arr]
            arr = np.array(arr)
            arr = arr[arr != 3]
            grouped[(int(animal), day)].append((parse_trial_value(trial), arr))

    groups = []
    for (animal, day), items in sorted(grouped.items()):
        items = sorted(items, key=lambda item: item[0])
        groups.append(
            {
                "animal": animal,
                "day": day,
                "label": f"Animal {animal} Day {day}",
                "short_label": f"A{animal}-D{day}",
                "sequences": [arr for _, arr in items],
            }
        )

    return groups


def animal_day_groups(animals=None, prediction=True):
    if prediction:
        return group_predictions_by_animal_day(animals=animals)
    return group_observed_by_animal_day(animals=animals)


def ordered_valid_triplet_indices():
    xyx = []
    xyz = []

    for i in range(27):
        t = decode(i)
        if t[0] == t[1] or t[1] == t[2]:
            continue
        if t[0] == t[2]:
            xyx.append(i)
        elif len(set(t)) == 3:
            xyz.append(i)

    return np.array(xyx + xyz, dtype=int)


def triplet_labels(indices):
    abbrev = {"ltube": "L", "ppball": "P", "pvccap": "V"}
    return ["-".join(abbrev[s] for s in decode(i)) for i in indices]


def compute_observed_and_random(sequences, n_random):
    valid_mask = ordered_valid_triplet_indices()

    def renormalize_over_mask(p, mask):
        p = np.asarray(p, dtype=float).copy()
        total = p[..., mask].sum(axis=-1, keepdims=True)
        out = np.zeros_like(p)
        out[..., mask] = p[..., mask] / np.where(total > 0, total, 1.0)
        return out

    def entropy_over_mask(p, mask):
        p_valid = np.asarray(p, dtype=float)[..., mask]
        p_valid = p_valid[p_valid > 0]
        if p_valid.size == 0:
            return np.nan
        return -np.sum(p_valid * np.log(p_valid))

    _, obs_triplets = triplets(sequences)
    _, p_obs_full = entropy(obs_triplets)
    p_obs = renormalize_over_mask(p_obs_full, valid_mask)
    h_obs = entropy_over_mask(p_obs, valid_mask)

    probs_list = []
    entropy_list = []

    for _ in range(n_random):
        _, random_triplets = triplets(sequences, shuffle=True)
        _, p_rand_full = entropy(random_triplets)
        p_rand = renormalize_over_mask(p_rand_full, valid_mask)
        h_rand = entropy_over_mask(p_rand, valid_mask)
        probs_list.append(p_rand)
        entropy_list.append(h_rand)

    return (
        obs_triplets,
        h_obs,
        p_obs,
        np.array(entropy_list, dtype=float),
        np.array(probs_list, dtype=float),
    )


def style_triplet_axis(ax, x, x_labels):
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
    ax.axvline(5.5, color="0.5", linestyle="--", linewidth=1)
    ax.text(0.24, 1.02, "X-Y-X", transform=ax.transAxes, ha="center", va="bottom")
    ax.text(0.76, 1.02, "X-Y-Z", transform=ax.transAxes, ha="center", va="bottom")


def add_entropy_summary(ax, h_obs, h_rand):
    h_mean = np.nanmean(h_rand)
    h_std = np.nanstd(h_rand)
    z = (h_obs - h_mean) / h_std if h_std > 0 else np.nan

    ax.text(
        0.98,
        0.98,
        f"H_obs = {h_obs:.3f}\nH_rand = {h_mean:.3f} ± {h_std:.3f}\nz = {z:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )


def xyx_xyz_probs(prob_array):
    prob_array = np.asarray(prob_array, dtype=float)
    return np.array(
        [
            np.nansum(prob_array[..., :6], axis=-1),
            np.nansum(prob_array[..., 6:], axis=-1),
        ]
    ).T


def standard_error(values, axis=0):
    values = np.asarray(values, dtype=float)
    valid_counts = np.sum(np.isfinite(values), axis=axis)
    std = np.nanstd(values, axis=axis)

    with np.errstate(invalid="ignore", divide="ignore"):
        sem = std / np.sqrt(valid_counts)

    if np.isscalar(sem):
        if not np.isfinite(sem):
            return 0.0
        return sem

    sem = np.asarray(sem, dtype=float)
    sem[~np.isfinite(sem)] = 0.0
    return sem


def bounded_errorbar(values, errors, y_min=0.0, y_max=None):
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)

    lower = np.minimum(errors, np.maximum(values - y_min, 0))
    if y_max is None:
        upper = errors
    else:
        upper = np.minimum(errors, np.maximum(y_max - values, 0))

    return np.vstack([lower, upper])


def add_observed_scatter_points(ax, x_positions, observed_points, offset_width=0.18):
    observed_points = np.asarray(observed_points, dtype=float)

    if observed_points.ndim != 2:
        raise ValueError("observed_points must be 2D: (n_units, n_positions)")
    if observed_points.shape[1] != len(x_positions):
        raise ValueError("observed_points.shape[1] must match len(x_positions)")

    n_units = observed_points.shape[0]
    if n_units == 0:
        return

    if n_units == 1:
        offsets = np.array([0.0], dtype=float)
    else:
        offsets = np.linspace(-offset_width, offset_width, n_units)

    x_positions = np.asarray(x_positions, dtype=float)

    for unit_idx in range(n_units):
        y = observed_points[unit_idx]
        valid = np.isfinite(y)
        if not np.any(valid):
            continue

        ax.scatter(
            x_positions[valid] + offsets[unit_idx],
            y[valid],
            s=32,
            color="black",
            alpha=0.8,
            zorder=5,
        )


def summarize_from_group_metrics(member_metrics, mask):
    observed_matrix = np.vstack([metric["p_obs"][mask] for metric in member_metrics])
    observed_mean = np.nanmean(observed_matrix, axis=0)
    observed_sem = standard_error(observed_matrix, axis=0)

    random_member_means = np.vstack(
        [np.nanmean(metric["p_rand"][:, mask], axis=0) for metric in member_metrics]
    )
    random_mean = np.nanmean(random_member_means, axis=0)
    random_sem = standard_error(random_member_means, axis=0)

    observed_xyx_xyz_matrix = xyx_xyz_probs(observed_matrix)
    random_xyx_xyz_matrix = xyx_xyz_probs(random_member_means)

    h_obs_values = np.array([metric["h_obs"] for metric in member_metrics], dtype=float)
    h_rand_member_means = np.array(
        [np.nanmean(metric["h_rand"]) for metric in member_metrics],
        dtype=float,
    )

    return {
        "observed_mean": observed_mean,
        "observed_sem": observed_sem,
        "observed_matrix": observed_matrix,
        "random_mean": random_mean,
        "random_sem": random_sem,
        "random_matrix": random_member_means,
        "xyx_xyz_mean": np.nanmean(observed_xyx_xyz_matrix, axis=0),
        "xyx_xyz_sem": standard_error(observed_xyx_xyz_matrix, axis=0),
        "xyx_xyz_matrix": observed_xyx_xyz_matrix,
        "random_xyx_xyz_mean": np.nanmean(random_xyx_xyz_matrix, axis=0),
        "random_xyx_xyz_sem": standard_error(random_xyx_xyz_matrix, axis=0),
        "random_xyx_xyz_matrix": random_xyx_xyz_matrix,
        "h_obs_mean": np.nanmean(h_obs_values),
        "h_obs_sem": standard_error(h_obs_values, axis=0),
        "h_rand_mean": np.nanmean(h_rand_member_means),
        "h_rand_sem": standard_error(h_rand_member_means, axis=0),
        "h_rand_members": h_rand_member_means,
        "n_members": len(member_metrics),
    }


def summarize_from_summaries(member_summaries):
    observed_matrix = np.vstack([summary["observed_mean"] for summary in member_summaries])
    random_matrix = np.vstack([summary["random_mean"] for summary in member_summaries])

    observed_xyx_xyz_matrix = np.vstack(
        [summary["xyx_xyz_mean"] for summary in member_summaries]
    )
    random_xyx_xyz_matrix = np.vstack(
        [summary["random_xyx_xyz_mean"] for summary in member_summaries]
    )

    h_obs_values = np.array([summary["h_obs_mean"] for summary in member_summaries], dtype=float)
    h_rand_values = np.array(
        [summary["h_rand_mean"] for summary in member_summaries],
        dtype=float,
    )

    return {
        "observed_mean": np.nanmean(observed_matrix, axis=0),
        "observed_sem": standard_error(observed_matrix, axis=0),
        "observed_matrix": observed_matrix,
        "random_mean": np.nanmean(random_matrix, axis=0),
        "random_sem": standard_error(random_matrix, axis=0),
        "random_matrix": random_matrix,
        "xyx_xyz_mean": np.nanmean(observed_xyx_xyz_matrix, axis=0),
        "xyx_xyz_sem": standard_error(observed_xyx_xyz_matrix, axis=0),
        "xyx_xyz_matrix": observed_xyx_xyz_matrix,
        "random_xyx_xyz_mean": np.nanmean(random_xyx_xyz_matrix, axis=0),
        "random_xyx_xyz_sem": standard_error(random_xyx_xyz_matrix, axis=0),
        "random_xyx_xyz_matrix": random_xyx_xyz_matrix,
        "h_obs_mean": np.nanmean(h_obs_values),
        "h_obs_sem": standard_error(h_obs_values, axis=0),
        "h_rand_mean": np.nanmean(h_rand_values),
        "h_rand_sem": standard_error(h_rand_values, axis=0),
        "h_rand_members": h_rand_values,
        "n_members": len(member_summaries),
    }


def build_summary_collections(groups, metrics_by_group, mask):
    summaries_by_animal = {}
    summaries_by_day = {}

    animals = sorted({group["animal"] for group in groups})
    days = sorted({group["day"] for group in groups})

    for animal in animals:
        members = [group for group in groups if group["animal"] == animal]
        member_metrics = [metrics_by_group[(m["animal"], m["day"])] for m in members]
        summaries_by_animal[animal] = summarize_from_group_metrics(member_metrics, mask)

    for day in days:
        members = [group for group in groups if group["day"] == day]
        member_metrics = [metrics_by_group[(m["animal"], m["day"])] for m in members]
        summaries_by_day[day] = summarize_from_group_metrics(member_metrics, mask)

    overall_summary = summarize_from_summaries(
        [summaries_by_animal[animal] for animal in animals]
    )

    return summaries_by_animal, summaries_by_day, overall_summary


def plot_probability_comparison(
    observed_probs,
    random_probs,
    x,
    x_labels,
    title,
    out_path,
    observed_err=None,
    random_err=None,
    h_obs=None,
    h_rand=None,
    observed_points=None,
):
    fig, ax = plt.subplots(figsize=(10, 5))
    y_max = 0.15

    observed_probs = np.asarray(observed_probs, dtype=float)
    if observed_err is None:
        observed_err = np.zeros_like(observed_probs)
    else:
        observed_err = np.asarray(observed_err, dtype=float)

    if random_err is None:
        random_probs = np.asarray(random_probs, dtype=float)
        rand_mean = np.nanmean(random_probs, axis=0)
        rand_err = np.nanstd(random_probs, axis=0)
    else:
        rand_mean = np.asarray(random_probs, dtype=float)
        rand_err = np.asarray(random_err, dtype=float)

    ax.errorbar(
        x,
        observed_probs,
        yerr=bounded_errorbar(observed_probs, observed_err, y_min=0.0, y_max=y_max),
        fmt="o",
        capsize=5,
        label="Observed",
        zorder=3,
    )
    ax.errorbar(
        x,
        rand_mean,
        yerr=bounded_errorbar(rand_mean, rand_err, y_min=0.0, y_max=y_max),
        fmt="s",
        capsize=5,
        label="Random",
        zorder=2,
    )

    if observed_points is not None:
        add_observed_scatter_points(ax, x, observed_points, offset_width=0.18)

    style_triplet_axis(ax, x, x_labels)
    ax.set_xlabel("Triplet")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, y_max)
    ax.set_title(title)
    ax.legend()

    if h_obs is not None and h_rand is not None:
        add_entropy_summary(ax, h_obs, h_rand)

    fig.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def xyx_xyz_out_path(prob_out_path):
    root, ext = os.path.splitext(prob_out_path)
    return f"{root}_xyx_xyz{ext}"


def plot_xyx_xyz_probability_comparison(
    observed_probs,
    random_probs,
    title,
    out_path,
    observed_err=None,
    random_err=None,
    h_obs=None,
    h_rand=None,
    observed_points=None,
):
    obs_summary = np.asarray(observed_probs, dtype=float)
    y_max = 0.7

    if obs_summary.ndim != 1:
        obs_summary = np.nanmean(obs_summary, axis=0)

    if observed_err is None:
        observed_err = np.zeros_like(obs_summary)
    else:
        observed_err = np.asarray(observed_err, dtype=float)

    if random_err is None:
        rand_summary = xyx_xyz_probs(random_probs)
        rand_mean = np.nanmean(rand_summary, axis=0)
        rand_err = np.nanstd(rand_summary, axis=0)
    else:
        rand_mean = np.asarray(random_probs, dtype=float)
        rand_err = np.asarray(random_err, dtype=float)

    labels = ["X-Y-X", "X-Y-Z"]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.bar(
        x - width / 2,
        obs_summary,
        width=width,
        yerr=bounded_errorbar(obs_summary, observed_err, y_min=0.0, y_max=y_max),
        capsize=5,
        color="tab:blue",
        alpha=0.85,
        label="Observed",
        zorder=2,
    )
    ax.bar(
        x + width / 2,
        rand_mean,
        width=width,
        yerr=bounded_errorbar(rand_mean, rand_err, y_min=0.0, y_max=y_max),
        capsize=5,
        color="tab:orange",
        alpha=0.85,
        label="Random",
        zorder=2,
    )

    if observed_points is not None:
        observed_bar_centers = x - width / 2
        add_observed_scatter_points(
            ax,
            observed_bar_centers,
            observed_points,
            offset_width=0.08,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Triplet Class")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, y_max)
    ax.set_title(title)
    ax.legend()

    if h_obs is not None and h_rand is not None:
        add_entropy_summary(ax, h_obs, h_rand)

    fig.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    PREDICTION = True
    N_RANDOM = 1000
    animals = [1, 4, 5, 6, 7, 8]

    os.makedirs(PLOT_DIR, exist_ok=True)

    groups = animal_day_groups(animals=animals, prediction=PREDICTION)
    if len(groups) == 0:
        raise RuntimeError(
            "No animal-day groups found. Run extraction.py first to generate "
            "animal_trial_day.npy files."
        )

    entropies = []
    random_probs_per_group = {}
    random_entropies_per_group = {}
    metrics_by_group = {}

    mask = ordered_valid_triplet_indices()
    base_labels = triplet_labels(mask)
    x = np.arange(len(mask))

    for group in groups:
        (
            group_triplets,
            h_obs,
            p_obs,
            h_rand,
            p_rand,
        ) = compute_observed_and_random(group["sequences"], N_RANDOM)

        entropies.append(h_obs)

        key = (group["animal"], group["day"])
        random_probs_per_group[key] = p_rand
        random_entropies_per_group[key] = h_rand
        metrics_by_group[key] = {
            "triplets": group_triplets,
            "h_obs": h_obs,
            "p_obs": p_obs,
            "h_rand": h_rand,
            "p_rand": p_rand,
        }

        print(
            f"{group['label']}: triplets shape = {group_triplets.shape}, "
            f"H = {h_obs}"
        )

    entropies = np.array(entropies, dtype=float)
    random_entropies_all = np.concatenate(
        [random_entropies_per_group[(g["animal"], g["day"])] for g in groups],
        axis=0,
    )

    summaries_by_animal, summaries_by_day, overall_summary = build_summary_collections(
        groups,
        metrics_by_group,
        mask,
    )

    overall_out_path = os.path.join(PLOT_DIR, "Probability.pdf")
    plot_probability_comparison(
        observed_probs=overall_summary["observed_mean"],
        observed_err=overall_summary["observed_sem"],
        random_probs=overall_summary["random_mean"],
        random_err=overall_summary["random_sem"],
        observed_points=overall_summary["observed_matrix"],
        x=x,
        x_labels=base_labels,
        title="Probability Across Animals (Unweighted Mean ± SEM)",
        out_path=overall_out_path,
        h_obs=overall_summary["h_obs_mean"],
        h_rand=overall_summary["h_rand_members"],
    )
    plot_xyx_xyz_probability_comparison(
        observed_probs=overall_summary["xyx_xyz_mean"],
        observed_err=overall_summary["xyx_xyz_sem"],
        random_probs=overall_summary["random_xyx_xyz_mean"],
        random_err=overall_summary["random_xyx_xyz_sem"],
        observed_points=overall_summary["xyx_xyz_matrix"],
        title="X-Y-X vs X-Y-Z Across Animals (Unweighted Mean ± SEM)",
        out_path=xyx_xyz_out_path(overall_out_path),
        h_obs=overall_summary["h_obs_mean"],
        h_rand=overall_summary["h_rand_members"],
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.hist(entropies, color="tab:blue", alpha=0.7, label="Observed")
    ax1.set_ylabel("Observed Count", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.hist(random_entropies_all, color="tab:orange", alpha=0.7, label="Random")
    ax2.set_ylabel("Random Count", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    ax1.set_xlabel("Entropy")
    fig.legend(loc="upper right", bbox_to_anchor=(0.95, 0.95))
    fig.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "Entropy.pdf"))
    plt.close(fig)

    for group in groups:
        key = (group["animal"], group["day"])
        metrics = metrics_by_group[key]
        group_out_path = os.path.join(
            PLOT_DIR,
            f"Probability_animal_{group['animal']}_day_{group['day']}.pdf",
        )
        plot_probability_comparison(
            observed_probs=metrics["p_obs"][mask],
            random_probs=metrics["p_rand"][:, mask],
            x=x,
            x_labels=base_labels,
            title=f"Animal {group['animal']} Day {group['day']} Triplet Distribution",
            out_path=group_out_path,
            h_obs=metrics["h_obs"],
            h_rand=metrics["h_rand"],
        )
        plot_xyx_xyz_probability_comparison(
            observed_probs=xyx_xyz_probs(metrics["p_obs"][mask]),
            random_probs=metrics["p_rand"][:, mask],
            title=f"Animal {group['animal']} Day {group['day']} X-Y-X vs X-Y-Z",
            out_path=xyx_xyz_out_path(group_out_path),
            h_obs=metrics["h_obs"],
            h_rand=metrics["h_rand"],
        )

    for animal, summary in sorted(summaries_by_animal.items()):
        animal_out_path = os.path.join(PLOT_DIR, f"Probability_animal_{animal}.pdf")
        plot_probability_comparison(
            observed_probs=summary["observed_mean"],
            observed_err=summary["observed_sem"],
            random_probs=summary["random_mean"],
            random_err=summary["random_sem"],
            observed_points=summary["observed_matrix"],
            x=x,
            x_labels=base_labels,
            title=f"Animal {animal} All Days (Unweighted Mean ± SEM Across Days)",
            out_path=animal_out_path,
            h_obs=summary["h_obs_mean"],
            h_rand=summary["h_rand_members"],
        )
        plot_xyx_xyz_probability_comparison(
            observed_probs=summary["xyx_xyz_mean"],
            observed_err=summary["xyx_xyz_sem"],
            random_probs=summary["random_xyx_xyz_mean"],
            random_err=summary["random_xyx_xyz_sem"],
            observed_points=summary["xyx_xyz_matrix"],
            title=f"Animal {animal} All Days X-Y-X vs X-Y-Z (Unweighted Mean ± SEM)",
            out_path=xyx_xyz_out_path(animal_out_path),
            h_obs=summary["h_obs_mean"],
            h_rand=summary["h_rand_members"],
        )

    for day, summary in sorted(summaries_by_day.items()):
        day_out_path = os.path.join(PLOT_DIR, f"Probability_day_{day}.pdf")
        plot_probability_comparison(
            observed_probs=summary["observed_mean"],
            observed_err=summary["observed_sem"],
            random_probs=summary["random_mean"],
            random_err=summary["random_sem"],
            observed_points=summary["observed_matrix"],
            x=x,
            x_labels=base_labels,
            title=f"Day {day} All Animals (Unweighted Mean ± SEM Across Animals)",
            out_path=day_out_path,
            h_obs=summary["h_obs_mean"],
            h_rand=summary["h_rand_members"],
        )
        plot_xyx_xyz_probability_comparison(
            observed_probs=summary["xyx_xyz_mean"],
            observed_err=summary["xyx_xyz_sem"],
            random_probs=summary["random_xyx_xyz_mean"],
            random_err=summary["random_xyx_xyz_sem"],
            observed_points=summary["xyx_xyz_matrix"],
            title=f"Day {day} All Animals X-Y-X vs X-Y-Z (Unweighted Mean ± SEM)",
            out_path=xyx_xyz_out_path(day_out_path),
            h_obs=summary["h_obs_mean"],
            h_rand=summary["h_rand_members"],
        )

    """
    Option B used throughout:
    - animal-day plots: direct group distributions
    - per-animal aggregate: unweighted mean across that animal's days
    - per-day aggregate: unweighted mean across animals present that day
    - overall aggregate: unweighted mean across animals

    For X-Y-X vs X-Y-Z:
    - for each unit, X-Y-X is the sum of that unit's six X-Y-X probabilities
    - then those X-Y-X values are averaged unweighted across units
    - SEM is computed across those unit-level X-Y-X values

    Aggregate observed plots additionally overlay one dot per contributing
    member with a fixed horizontal offset so similar values do not overlap
    as much.
    """
