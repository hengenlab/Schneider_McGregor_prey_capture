import os
import csv
import pickle
import re
# import functools
# from functools import cache
from multiprocessing import Pool, cpu_count

import cv2
import matplotlib
import numpy as np
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from get_entropy import triplets, decode
from model import feat2d, hier_labels
import ast

MODEL = "xgb"
SMOOTHING = 15

ANIMALS = [1, 4, 5, 6, 7, 8]
TRIAL_MIN = 7
TRIAL_MAX = 54

SAVE_NPY = True
SAVE_VIDEO_FULL = False
SAVE_VIDEO_LABELED_ONLY = False
TRANSITION_WINDOW_HALF_FRAMES = 15 * 60 * 5

folder = os.path.dirname(os.path.abspath(__file__))
parent_folder = os.path.dirname(folder)

trial_out_dir = os.path.join(folder, "trial")
video_out_dir = os.path.join(folder, "output")
video_full_out_dir = os.path.join(video_out_dir, "full")
video_labeled_out_dir = os.path.join(video_out_dir, "labeled_only")
csv_out_path = os.path.join(folder, "animal_trial_ratio.csv")
trial_plot_dir = os.path.join(folder, "trial_plots")
transition_interval_csv_out_path = os.path.join(
    folder,
    "animal_trial_transition_intervals.csv"
)
transition_interval_hist_out_path = os.path.join(
    trial_plot_dir,
    "transition_interval_histogram.pdf"
)
transition_window_hist_out_path = os.path.join(
    trial_plot_dir,
    "transition_window_count_histogram.pdf"
)

os.makedirs(trial_out_dir, exist_ok=True)
os.makedirs(video_full_out_dir, exist_ok=True)
os.makedirs(video_labeled_out_dir, exist_ok=True)
os.makedirs(trial_plot_dir, exist_ok=True)

# model_path = os.path.join(
#     parent_folder,
#     "Behaviorial_Benchmarking",
#     "models",
#     f"hierarchical_{MODEL}_general.pkl"
# )

model_path = os.path.join(folder, f"hierarchical_{MODEL}_general.pkl")


def get_state_array(data_trial_raw):
    """Vectorized state assignment from tristate columns."""
    hunt = data_trial_raw[("tristate", "hunt")].to_numpy()
    away = data_trial_raw[("tristate", "away")].to_numpy()
    giveup = data_trial_raw[("tristate", "giveup")].to_numpy()
    state = np.full(len(data_trial_raw), "unknown", dtype=object)
    state[hunt == 1] = "hunt"
    state[(away == 1) & (hunt != 1)] = "away"
    state[(giveup == 1) & (hunt != 1) & (away != 1)] = "giveup"
    return state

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

data = load_polygon(os.path.join(folder, "polygon.pkl"))


__model = None
TRANSITION_LABELS = {
    0: "L",
    1: "P",
    2: "V",
}
TRANSITION_PAIRS = [
    (src, dst)
    for src in sorted(TRANSITION_LABELS)
    for dst in sorted(TRANSITION_LABELS)
    if src != dst
]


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


def sanitize_day_label(value):
    if value is None or pd.isna(value):
        return "unknown"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y%m%d")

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
    if video_name is None or pd.isna(video_name):
        return "unknown"

    match = re.search(r"(\d{8})", str(video_name))
    if match is not None:
        return match.group(1)

    return "unknown"


def resolve_day_label(data_trial_raw, day_col=None):
    if day_col is None:
        day_col = find_day_column(data_trial_raw)

    if day_col is not None:
        day_values = data_trial_raw[day_col].dropna().unique()
        if len(day_values) > 0:
            return sanitize_day_label(day_values[0])

    video_col = ("basic_info", "striped_video_fn")
    if video_col in data_trial_raw.columns and data_trial_raw.shape[0] > 0:
        return day_from_video_filename(data_trial_raw[video_col].iloc[0])

    return "unknown"


DAY_COLUMN = find_day_column(data)

def transition_interval_key(src, dst):
    return f"{TRANSITION_LABELS[src]}_to_{TRANSITION_LABELS[dst]}_intervals"


def transition_name(src, dst):
    return f"{TRANSITION_LABELS[src]} -> {TRANSITION_LABELS[dst]}"


def transition_window_count_key(src, dst):
    return f"{TRANSITION_LABELS[src]}_to_{TRANSITION_LABELS[dst]}_window_counts"


# @cache
def gaussian_kernel(size, sigma):
    x = np.arange(size) - (size - 1) / 2
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def majority_smooth(prediction, window):
    """
    Original majority smoothing on a contiguous prediction array.
    Keeps current label on ties.
    """
    if window <= 1 or len(prediction) == 0:
        return prediction

    prediction = np.asarray(prediction, dtype=int)
    half = window // 2
    n = len(prediction)
    n_classes = int(prediction.max()) + 1

    pad_val = n_classes
    padded = np.pad(prediction, (half, half), constant_values=pad_val)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, window_shape=window
    )
    counts = (windows[..., None] == np.arange(n_classes)).sum(axis=1)
    max_counts = counts.max(axis=1)
    keep_current = counts[np.arange(n), prediction] == max_counts
    first_winner = counts.argmax(axis=1)

    return np.where(keep_current, prediction, first_winner)


def enforce_min_run_length(prediction, min_len, invalid_labels=None):
    """
    Enforce that no valid label run shorter than min_len remains.

    Parameters
    ----------
    prediction : 1D array-like of int
        Sequence of labels.
    min_len : int
        Minimum allowed run length.
    invalid_labels : collection of int, optional
        Labels that should be treated as barriers and never merged across
        (e.g. {-1, 3}).

    Returns
    -------
    out : np.ndarray
        Sequence with short runs merged into neighbors until stable.

    Notes
    -----
    - If both neighboring runs have the same label, merge into that label.
    - If neighboring labels differ, merge into the longer neighboring run.
    - If only one valid neighbor exists, merge into that neighbor.
    - Invalid labels act as hard boundaries.
    """
    pred = np.asarray(prediction, dtype=int).copy()

    if pred.size == 0 or min_len <= 1:
        return pred

    if invalid_labels is None:
        invalid_labels = set()
    else:
        invalid_labels = set(invalid_labels)

    changed = True
    while changed:
        changed = False

        n = len(pred)
        if n == 0:
            break

        run_starts = np.r_[0, np.flatnonzero(pred[1:] != pred[:-1]) + 1]
        run_ends = np.r_[run_starts[1:], n]

        for run_idx, (start, end) in enumerate(zip(run_starts, run_ends)):
            label = pred[start]
            length = end - start

            if label in invalid_labels:
                continue

            if length >= min_len:
                continue

            left_exists = run_idx > 0
            right_exists = run_idx < len(run_starts) - 1

            left_label = pred[run_starts[run_idx - 1]] if left_exists else None
            right_label = pred[run_starts[run_idx + 1]] if right_exists else None

            left_len = (
                run_ends[run_idx - 1] - run_starts[run_idx - 1]
                if left_exists else 0
            )
            right_len = (
                run_ends[run_idx + 1] - run_starts[run_idx + 1]
                if right_exists else 0
            )

            left_valid = left_exists and (left_label not in invalid_labels)
            right_valid = right_exists and (right_label not in invalid_labels)

            replacement = None

            if left_valid and right_valid:
                if left_label == right_label:
                    replacement = left_label
                else:
                    if left_len > right_len:
                        replacement = left_label
                    elif right_len > left_len:
                        replacement = right_label
                    else:
                        replacement = left_label
            elif left_valid:
                replacement = left_label
            elif right_valid:
                replacement = right_label

            if replacement is not None and replacement != label:
                pred[start:end] = replacement
                changed = True
                break

    return pred


def contiguous_window_mask(frame_ids, window):
    """
    Return a boolean mask indicating which indices have a full smoothing
    window composed of strictly consecutive frame IDs.

    For window=15, index i is valid only if:
    frame_ids[i-7:i+8] == [f-7, ..., f, ..., f+7]
    """
    frame_ids = np.asarray(frame_ids, dtype=int)
    n = len(frame_ids)

    if n == 0:
        return np.zeros(0, dtype=bool)

    if window <= 1:
        return np.ones(n, dtype=bool)

    half = window // 2
    keep = np.zeros(n, dtype=bool)

    for i in range(half, n - half):
        local = frame_ids[i - half:i + half + 1]
        expected = np.arange(frame_ids[i] - half, frame_ids[i] + half + 1)
        keep[i] = np.array_equal(local, expected)

    return keep


def majority_smooth_adjacent(prediction, frame_ids, window, invalid_label=-1):
    """
    Apply majority smoothing only where the full temporal window is valid.
    Non-adjacent / edge frames are masked out as invalid_label.
    """
    prediction = np.asarray(prediction, dtype=int)
    frame_ids = np.asarray(frame_ids, dtype=int)

    if len(prediction) == 0:
        return np.array([], dtype=int), np.array([], dtype=bool)

    valid = contiguous_window_mask(frame_ids, window)

    if window <= 1:
        out = np.full_like(prediction, invalid_label)
        out[valid] = prediction[valid]
        return out, valid

    half = window // 2
    n_classes = int(prediction.max()) + 1
    out = np.full_like(prediction, invalid_label)

    for i in np.where(valid)[0]:
        win = prediction[i - half:i + half + 1]
        counts = np.bincount(win, minlength=n_classes)
        max_count = counts.max()

        if counts[prediction[i]] == max_count:
            out[i] = prediction[i]
        else:
            out[i] = counts.argmax()

    return out, valid


def normalize_keep_nan(model_obj, x):
    """
    Normalize the full feature matrix without dropping any rows.
    Assumes model_obj.normalize handles NaNs properly.
    """
    x = np.array(x, dtype=float, copy=True)  # ensure writable
    x_norm = model_obj.normalize(x)
    x_norm = np.asarray(x_norm, dtype=float)

    if x_norm.shape != x.shape:
        raise ValueError(
            f"normalize changed feature shape from {x.shape} to {x_norm.shape}; "
            "row alignment must be preserved."
        )

    return x_norm


def predict_keep_nan(model_obj, x, missing_label=3):
    """
    Predict on the full matrix while preserving row alignment.

    Rows with at least one valid feature are passed to the model.
    Rows with all features NaN are assigned missing_label directly.
    """
    x = np.asarray(x, dtype=float)

    if x.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {x.shape}")

    n_rows = x.shape[0]
    n_classes = len(hier_labels[0])

    proba = np.full((n_rows, n_classes), np.nan, dtype=float)
    pred = np.full(n_rows, missing_label, dtype=int)

    valid_rows = ~np.isnan(x).all(axis=1)

    if np.any(valid_rows):
        proba_valid = model_obj.predict_proba(x[valid_rows])
        proba_valid = np.asarray(proba_valid, dtype=float)

        if proba_valid.ndim != 2:
            raise ValueError(
                f"predict_proba returned invalid shape {proba_valid.shape}"
            )

        if proba_valid.shape[1] > n_classes:
            raise ValueError(
                f"predict_proba returned {proba_valid.shape[1]} classes, "
                f"but hier_labels[0] has {n_classes}"
            )

        proba[valid_rows, :proba_valid.shape[1]] = proba_valid
        pred[valid_rows] = np.argmax(proba_valid, axis=1)

    return pred, proba, valid_rows


def label_color(label):
    label_lower = str(label).lower()
    if "ltube" in label_lower:
        return (0, 200, 0)
    elif "ppball" in label_lower:
        return (200, 0, 200)
    elif "pvccap" in label_lower:
        return (0, 165, 255)
    elif label_lower == "invalid":
        return (0, 0, 255)
    elif label_lower == "missing":
        return (0, 255, 255)
    else:
        return (200, 200, 200)


def draw_label(frame, label, value=None, extra_text=None):
    """
    Draw a semi-transparent label box on the frame.
    """
    _, width = frame.shape[:2]
    color = label_color(label)
    display_parts = [label]
    if value is not None:
        display_parts.append(str(int(value)))
    if extra_text is not None:
        display_parts.append(str(extra_text))
    display_label = " ".join(display_parts)

    font_scale = max(0.7, width / 1280)
    thickness = max(1, int(width / 640))
    text_size, _ = cv2.getTextSize(
        display_label,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness
    )

    pad = 6
    x0, y0 = 10, 10
    x1 = x0 + text_size[0] + 2 * pad
    y1 = y0 + text_size[1] + 2 * pad

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(
        frame,
        display_label,
        (x0 + pad, y0 + text_size[1] + pad - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )

    return frame


def extract_valid_runs(frame_ids, prediction_smooth):
    """
    Return contiguous runs of valid object labels.
    """
    frame_ids = np.asarray(frame_ids, dtype=int)
    prediction_smooth = np.asarray(prediction_smooth, dtype=int)
    valid_labels = set(TRANSITION_LABELS)
    runs = []

    if frame_ids.size == 0 or prediction_smooth.size == 0:
        return runs

    run_label = None
    run_start_frame = None
    run_end_frame = None
    run_length = 0

    for frame_id, label in zip(frame_ids, prediction_smooth):
        if label not in valid_labels:
            if run_label is not None:
                runs.append(
                    (run_label, run_start_frame, run_end_frame, run_length)
                )
                run_label = None
                run_start_frame = None
                run_end_frame = None
                run_length = 0
            continue

        if run_label is None:
            run_label = int(label)
            run_start_frame = int(frame_id)
            run_end_frame = int(frame_id)
            run_length = 1
            continue

        if label == run_label and frame_id == run_end_frame + 1:
            run_end_frame = int(frame_id)
            run_length += 1
            continue

        runs.append((run_label, run_start_frame, run_end_frame, run_length))
        run_label = int(label)
        run_start_frame = int(frame_id)
        run_end_frame = int(frame_id)
        run_length = 1

    if run_label is not None:
        runs.append((run_label, run_start_frame, run_end_frame, run_length))

    return runs


def extract_transition_events(frame_ids, prediction_smooth):
    """
    Extract transition events between adjacent valid runs.
    """
    runs = extract_valid_runs(frame_ids, prediction_smooth)
    events = []

    for prev_run, next_run in zip(runs[:-1], runs[1:]):
        prev_label, _, prev_end, prev_length = prev_run
        next_label, next_start, _, _ = next_run

        if next_start != prev_end + 1:
            continue

        if prev_label == next_label:
            continue

        events.append(
            {
                "src": prev_label,
                "dst": next_label,
                "transition_frame": int(next_start),
                "source_run_length": int(prev_length),
            }
        )

    return runs, events


def compute_run_lengths_by_frame(frame_ids, prediction_smooth):
    """
    Map each valid frame to the contiguous run length of its current smoothed
    label.
    """
    run_lengths = {}

    for _, run_start_frame, run_end_frame, run_length in extract_valid_runs(
        frame_ids,
        prediction_smooth,
    ):
        for frame_id in range(run_start_frame, run_end_frame + 1):
            run_lengths[int(frame_id)] = int(run_length)

    return run_lengths


def compute_transition_window_counts(frame_ids, transition_frames, half_window_frames):
    """
    Count how many transition events fall within +/- half_window_frames.
    """
    frame_ids = np.asarray(frame_ids, dtype=int)
    transition_frames = np.asarray(transition_frames, dtype=int)

    frame_counts = {}
    event_counts = np.zeros(transition_frames.size, dtype=int)

    if frame_ids.size == 0 or transition_frames.size == 0:
        for frame_id in frame_ids:
            frame_counts[int(frame_id)] = 0
        return frame_counts, event_counts

    transition_frames.sort()

    left_idx = np.searchsorted(
        transition_frames,
        frame_ids - half_window_frames,
        side="left",
    )
    right_idx = np.searchsorted(
        transition_frames,
        frame_ids + half_window_frames,
        side="right",
    )
    frame_window_counts = right_idx - left_idx

    for frame_id, count in zip(frame_ids, frame_window_counts):
        frame_counts[int(frame_id)] = int(count)

    event_left_idx = np.searchsorted(
        transition_frames,
        transition_frames - half_window_frames,
        side="left",
    )
    event_right_idx = np.searchsorted(
        transition_frames,
        transition_frames + half_window_frames,
        side="right",
    )
    event_counts = event_right_idx - event_left_idx

    return frame_counts, event_counts


def count_xyx_xyz(triplet_array):
    """
    Count XYX and XYZ from a (n, 3) triplet array.

    XYX: a, b, a with a != b
    XYZ: a, b, c with all distinct

    Returns:
      xyx_count, xyz_count, ratio
    where ratio = XYZ / (XYX + XYZ), matching your original implementation.
    """
    triplet_array = np.asarray(triplet_array, dtype=int)

    if (
        triplet_array.ndim != 2
        or triplet_array.shape[0] == 0
        or triplet_array.shape[1] != 3
    ):
        return 0, 0, np.nan

    a = triplet_array[:, 0]
    b = triplet_array[:, 1]
    c = triplet_array[:, 2]

    xyx_mask = (a == c) & (a != b)
    xyz_mask = (a != b) & (b != c) & (a != c)

    xyx_count = int(np.sum(xyx_mask))
    xyz_count = int(np.sum(xyz_mask))

    denom = xyx_count + xyz_count
    ratio = xyz_count / denom if denom > 0 else np.nan

    return xyx_count, xyz_count, ratio


def pred_to_label(pred, draw_invalid=True, draw_missing=True):
    if pred == -1:
        return "invalid" if draw_invalid else None
    if pred == 3:
        return "missing" if draw_missing else None
    return hier_labels[0][pred]


def init_worker(model_file):
    global __model
    with open(model_file, "rb") as f:
        __model = pickle.load(f)


def render_annotated_videos(
    vfn,
    full_out_path,
    labeled_only_out_path,
    frame_ids,
    prediction_smooth,
    transition_window_count_by_frame=None,
    draw_invalid=True,
    draw_missing=True,
):
    frame_ids = np.asarray(frame_ids, dtype=int)
    prediction_smooth = np.asarray(prediction_smooth, dtype=int)

    if frame_ids.size == 0:
        return {"full": None, "labeled_only": None}

    start_frame = int(frame_ids.min())
    end_frame = int(frame_ids.max())

    pred_by_frame = {
        int(fi): int(pred)
        for fi, pred in zip(frame_ids, prediction_smooth)
    }
    run_length_by_frame = compute_run_lengths_by_frame(frame_ids, prediction_smooth)
    if transition_window_count_by_frame is None:
        transition_window_count_by_frame = {}

    cap = cv2.VideoCapture(vfn)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vfn}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out_full = None
    out_labeled = None

    if SAVE_VIDEO_FULL:
        out_full = cv2.VideoWriter(full_out_path, fourcc, fps, (width, height))
        if not out_full.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open VideoWriter: {full_out_path}")

    if SAVE_VIDEO_LABELED_ONLY:
        out_labeled = cv2.VideoWriter(
            labeled_only_out_path, fourcc, fps, (width, height)
        )
        if not out_labeled.isOpened():
            if out_full is not None:
                out_full.release()
            cap.release()
            raise RuntimeError(
                f"Could not open VideoWriter: {labeled_only_out_path}"
            )

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame_idx = start_frame
    while current_frame_idx <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        pred = pred_by_frame.get(current_frame_idx, None)
        label = None
        label_value = None
        label_extra = None

        if pred is not None:
            label = pred_to_label(
                pred,
                draw_invalid=draw_invalid,
                draw_missing=draw_missing
            )
            if label is not None and pred in TRANSITION_LABELS:
                label_value = run_length_by_frame.get(current_frame_idx)
                window_count = transition_window_count_by_frame.get(
                    current_frame_idx,
                    0,
                )
                label_extra = f"10m:{int(window_count)}"

        if out_full is not None:
            frame_full = frame.copy()
            if label is not None:
                frame_full = draw_label(
                    frame_full,
                    label,
                    value=label_value,
                    extra_text=label_extra,
                )
            out_full.write(frame_full)

        if out_labeled is not None and label is not None:
            frame_labeled = frame.copy()
            frame_labeled = draw_label(
                frame_labeled,
                label,
                value=label_value,
                extra_text=label_extra,
            )
            out_labeled.write(frame_labeled)

        current_frame_idx += 1

    cap.release()

    if out_full is not None:
        out_full.release()

    if out_labeled is not None:
        out_labeled.release()

    return {
        "full": full_out_path if SAVE_VIDEO_FULL else None,
        "labeled_only": labeled_only_out_path if SAVE_VIDEO_LABELED_ONLY else None,
    }


def compute_transition_intervals(frame_ids, prediction_smooth):
    """
    Extract event-level transitions across contiguous valid frames.

    For a transition A -> B, the interval is the run length in frames spent in
    A immediately before the switch into B.
    """
    _, events = extract_transition_events(frame_ids, prediction_smooth)
    result = {transition_interval_key(src, dst): [] for src, dst in TRANSITION_PAIRS}

    for event in events:
        result[transition_interval_key(event["src"], event["dst"])].append(
            event["source_run_length"]
        )

    return result


def compute_transition_window_metrics(
    frame_ids,
    prediction_smooth,
    half_window_frames=TRANSITION_WINDOW_HALF_FRAMES,
):
    """
    For each transition event, count transitions within a centered 10-minute
    window, and also provide per-frame counts for the video overlay.
    """
    _, events = extract_transition_events(frame_ids, prediction_smooth)
    result = {
        transition_window_count_key(src, dst): []
        for src, dst in TRANSITION_PAIRS
    }

    transition_frames = np.array(
        [event["transition_frame"] for event in events],
        dtype=int,
    )
    frame_counts, event_counts = compute_transition_window_counts(
        frame_ids,
        transition_frames,
        half_window_frames,
    )

    for event, count in zip(events, event_counts):
        result[transition_window_count_key(event["src"], event["dst"])].append(
            int(count)
        )

    result["transition_window_count_by_frame"] = frame_counts
    return result


def process_trial(task):
    model_animal, trial = task

    data_animal = data[data[("basic_info", "animal")] == model_animal]
    data_trial_raw = data_animal[
        data_animal[("basic_info", "total_trial")] == trial
    ].copy()
    day_label = resolve_day_label(data_trial_raw, day_col=DAY_COLUMN)

    npy_path = os.path.join(
        trial_out_dir,
        f"{model_animal}_{trial}_{day_label}.npy"
    )
    full_mp4_path = os.path.join(
        video_full_out_dir,
        f"animal{model_animal}_trial{int(trial)}.mp4"
    )
    labeled_only_mp4_path = os.path.join(
        video_labeled_out_dir,
        f"animal{model_animal}_trial{int(trial)}.mp4"
    )

    result = {
        "animal": int(model_animal),
        "day": day_label,
        "trial": int(trial),
        "ratio": np.nan,
        "message": None,
        "transition_window_count_by_frame": {},
    }
    for src, dst in TRANSITION_PAIRS:
        result[transition_interval_key(src, dst)] = []
        result[transition_window_count_key(src, dst)] = []

    if data_trial_raw.shape[0] == 0:
        if SAVE_NPY:
            np.save(npy_path, np.array([], dtype=int))
        result["message"] = f"animal {model_animal} trial {trial}: empty trial"
        return result

    frame_ids = data_trial_raw[("basic_info", "frame_idx")].astype(int).to_numpy()

    feat_raw = data_trial_raw[feat2d].to_numpy(dtype=float)
    feat_norm = normalize_keep_nan(__model, feat_raw)

    prediction, prediction_proba, pred_valid_mask = predict_keep_nan(
        __model,
        feat_norm,
        missing_label=3
    )

    prediction_smooth, smooth_valid_mask = majority_smooth_adjacent(
        prediction,
        frame_ids,
        SMOOTHING,
        invalid_label=-1
    )

    prediction_smooth = enforce_min_run_length(
        prediction_smooth,
        min_len=SMOOTHING,
        invalid_labels={-1, 3},
    )
    result.update(compute_transition_intervals(frame_ids, prediction_smooth))
    result.update(compute_transition_window_metrics(frame_ids, prediction_smooth))

    mask = prediction_smooth != -1
    mask &= prediction_smooth != 3

    prediction_out = prediction_smooth[mask]

    if SAVE_NPY:
        np.save(npy_path, prediction_out)

    if SAVE_VIDEO_FULL or SAVE_VIDEO_LABELED_ONLY:
        vfn_rel = data_trial_raw[("basic_info", "striped_video_fn")].iloc[0]
        vfn = os.path.join(folder, "videos_clean", vfn_rel)

        render_annotated_videos(
            vfn=vfn,
            full_out_path=full_mp4_path,
            labeled_only_out_path=labeled_only_mp4_path,
            frame_ids=frame_ids,
            prediction_smooth=prediction_smooth,
            transition_window_count_by_frame=result["transition_window_count_by_frame"],
            draw_invalid=False,
            draw_missing=False,
        )

    if prediction_out.shape[0] == 0:
        result["message"] = (
            f"animal {model_animal} trial {trial}: no valid frames after masking"
        )
        return result

    triplet_arr, nptriplets = triplets([prediction_out], shuffle=False)
    xyx_count, xyz_count, xyx_ratio = count_xyx_xyz(triplet_arr)

    unique_trip, count_trip = np.unique(nptriplets, return_counts=True)
    zipped = sorted(zip(unique_trip, count_trip), key=lambda x: x[1], reverse=True)

    bin_count = ""
    for u, c in zipped:
        bin_count += f"{''.join(decode(u, simple=True))}: {c}, "

    result["ratio"] = float(xyx_ratio)
    result["message"] = (
        f"{model_animal}\t{int(trial)}\t{xyx_ratio:.4f}\t{bin_count}"
    )

    return result


def build_tasks():
    tasks = []

    for model_animal in ANIMALS:
        data_animal = data[data[("basic_info", "animal")] == model_animal]
        unique_trials = data_animal[("basic_info", "total_trial")].unique()

        for trial in unique_trials:
            if TRIAL_MIN <= trial <= TRIAL_MAX:
                tasks.append((model_animal, trial))

    tasks.sort(key=lambda x: (x[0], x[1]))
    return tasks


def save_ratio_csv(rows, out_path):
    rows_sorted = sorted(rows, key=lambda x: (x["animal"], x["trial"]))

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["animal", "trial", "ratio"])
        for row in rows_sorted:
            writer.writerow([row["animal"], row["trial"], row["ratio"]])


def save_transition_csv(rows, out_path):
    interval_rows = []

    for row in sorted(rows, key=lambda x: (x["animal"], x["trial"])):
        for src, dst in TRANSITION_PAIRS:
            intervals = row.get(transition_interval_key(src, dst), [])
            window_counts = row.get(transition_window_count_key(src, dst), [])
            for interval, window_count in zip(intervals, window_counts):
                interval_rows.append(
                    {
                        "animal": row["animal"],
                        "trial": row["trial"],
                        "transition": transition_name(src, dst),
                        "source_state": TRANSITION_LABELS[src],
                        "target_state": TRANSITION_LABELS[dst],
                        "interval_frames": int(interval),
                        "transitions_in_10min_window": int(window_count),
                    }
                )

    fieldnames = [
        "animal",
        "trial",
        "transition",
        "source_state",
        "target_state",
        "interval_frames",
        "transitions_in_10min_window",
    ]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(interval_rows)


def plot_transition_histogram(rows, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    axes = axes.ravel()
    all_values = []

    for src, dst in TRANSITION_PAIRS:
        for row in rows:
            all_values.extend(row.get(transition_interval_key(src, dst), []))

    all_values = np.asarray(all_values, dtype=float)
    all_values = all_values[np.isfinite(all_values) & (all_values > 0)]

    if all_values.size > 0:
        global_min = float(all_values.min())
        global_max = float(all_values.max())
        if global_min == global_max:
            global_min = max(1.0, global_min / 1.5)
            global_max = global_max * 1.5
        bins = np.logspace(
            np.log10(global_min),
            np.log10(global_max),
            num=25,
        )
    else:
        global_min = 1.0
        global_max = 10.0
        bins = np.logspace(np.log10(global_min), np.log10(global_max), num=25)

    for ax, (src, dst) in zip(axes, TRANSITION_PAIRS):
        values = []
        for row in rows:
            values.extend(row.get(transition_interval_key(src, dst), []))
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values) & (values > 0)]

        if values.size > 0:
            ax.hist(
                values,
                bins=bins,
                color="tab:blue",
                alpha=0.75,
                edgecolor="black",
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No valid trials",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        ax.set_title(transition_name(src, dst))
        ax.set_xscale("log")
        ax.set_xlim(global_min, global_max)
        ax.set_xlabel("Frames in source state before transition")
        ax.set_ylabel("Count")

    fig.suptitle("Histogram of transition intervals by transition type")
    fig.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def plot_transition_window_histogram(rows, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    axes = axes.ravel()
    all_values = []

    for src, dst in TRANSITION_PAIRS:
        for row in rows:
            all_values.extend(row.get(transition_window_count_key(src, dst), []))

    all_values = np.asarray(all_values, dtype=int)

    if all_values.size > 0:
        global_min = int(all_values.min())
        global_max = int(all_values.max())
        bins = np.arange(global_min, global_max + 2) - 0.5
    else:
        global_min = 0
        global_max = 1
        bins = np.arange(global_min, global_max + 2) - 0.5

    for ax, (src, dst) in zip(axes, TRANSITION_PAIRS):
        values = []
        for row in rows:
            values.extend(row.get(transition_window_count_key(src, dst), []))
        values = np.asarray(values, dtype=int)

        if values.size > 0:
            ax.hist(
                values,
                bins=bins,
                color="tab:green",
                alpha=0.75,
                edgecolor="black",
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No valid transitions",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        ax.set_title(transition_name(src, dst))
        ax.set_xlim(global_min - 0.5, global_max + 0.5)
        ax.set_xlabel("Transitions within +/-5 minutes")
        ax.set_ylabel("Count")

    fig.suptitle("Histogram of local 10-minute transition counts")
    fig.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main():
    tasks = build_tasks()

    if len(tasks) == 0:
        print("No trials to process.")
        return

    n_workers = min(cpu_count(), len(tasks))
    print(f"Processing {len(tasks)} trials with {n_workers} workers")

    results = []

    with Pool(
        processes=n_workers,
        initializer=init_worker,
        initargs=(model_path,),
    ) as pool:
        for result in tqdm(
            pool.imap_unordered(process_trial, tasks),
            total=len(tasks)
        ):
            results.append(result)
            # if result["message"] is not None:
            #     print(result["message"])

    save_ratio_csv(results, csv_out_path)
    save_transition_csv(results, transition_interval_csv_out_path)
    plot_transition_histogram(results, transition_interval_hist_out_path)
    plot_transition_window_histogram(results, transition_window_hist_out_path)
    print(f"Saved ratio CSV to: {csv_out_path}")
    print(f"Saved transition CSV to: {transition_interval_csv_out_path}")
    print(f"Saved transition histogram to: {transition_interval_hist_out_path}")
    print(f"Saved transition-window histogram to: {transition_window_hist_out_path}")


if __name__ == "__main__":
    main()
