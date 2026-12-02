# Schneider & McGregor, enriched prey capture

Analysis code for the manuscript on prey capture learning in cluttered environments.

Six mice hunted live cockroaches (*Shelfordella lateralis*) in an arena containing four
objects: a platform (PVC cap), ping-pong balls, a long tube, and a short tube. Behavior
was tracked at 15 FPS, segmented into pursuit and search states, and scored for
object-directed actions with a hierarchical XGBoost classifier. An agent-based model in
a predator-prey gridworld was run alongside the experiments to ask which features of the
behavior require environmental complexity.

The central result is that clutter reveals an axis of learning that sparse arenas do
not. Animals reorganize their search strategy over training and converge toward the
spatial distribution of the prey, without a matching change in pursuit kinematics.

## Related repositories

The agent-based predator-prey model used in Figures 4 and 5 lives in its own
repository: https://github.com/LevensteinLab/prey-capture. This repository contains the analysis of that model's
output, not the model itself.

## Citation

> Schneider A.\*, McGregor J.N.\*, et al. (2026). Environmental complexity reveals
> memory-guided search as the locus of learning in prey capture. *eLife*
> (Reviewed Preprint).
>
> \* These authors contributed equally.

## Conventions used throughout

**Day labeling.** Days are stored in the data as 2 through 9 and displayed in the
figures as 1 through 8. Day 1 and day 10 are empty-arena sessions and are dropped from
the enriched analyses. Notebooks either filter with `.between(2, 9)` or subtract 1 at
plotting time, so a day number in a variable name does not always mean the same thing as
a day number on an axis. This is the most common source of confusion when reading the
code.

**Animal IDs.** Animals are `1, 4, 5, 6, 7, 8` in the data and are displayed as Mouse 1
through Mouse 6. The per-animal color map is the same across figures:

```python
ANIMAL_COLORS = {1: "#f26b6d", 4: "#faa850", 5: "#ffd53d",
                 6: "#78c479", 7: "#80bce7", 8: "#a595c8"}
```

**Trial numbering.** `total_trial` runs continuously across days. Enriched trials are 7
through 54, six per day. Some notebooks use `>= 6`, some `>= 7`, depending on whether the
first trial of day 2 is being treated as a warm-up.

**Behavioral state.** The `tristate` columns are three one-hot flags: `hunt` (pursuit),
`away` (search), and `giveup`. Frames where no flag or more than one flag is set exist in
the data, so notebooks that need clean state assignment mask on exactly one flag being
set rather than on `hunt == 1` alone.

**Speed units.** Tracking is in pixels. Pixel differences are divided by 15 (the frame
rate) to give pixels per second, and the arena reference width of 25.87 cm converts to
cm/s. Speed distributions are trimmed at the 90th percentile before normalizing, which
removes tracking jumps.

## Repository contents

### Figure 1, capture performance and behavioral embedding

**`Figure1/Figure1_capture_times.ipynb`**
Learning curves. Reads `capture_times.csv`, one row per trial with `animal`, `day`,
`trial_by_day`, `all_trials`, and `time_to_capture` (NaN for a failed trial). Produces
per-animal logistic fits of capture success against trial, log-scaled regression of trial
duration, and day-binned bar plots with per-animal points. Failed trials are censored at
the 1800 s session limit for the duration plots and dropped entirely for the models of
capture latency. Statistics are fit in R through `rpy2`: a linear mixed model of capture
time with day and within-day trial as fixed effects and animal as a random intercept, a
binomial GLMER for trial-level success, and likelihood ratio tests against the
corresponding null models. A short section at the end compares AIC for linear against
log fits to justify the log-scaled trend lines.

**`Figure1/Figure1_mean_speed.ipynb`**
Kinematics across training. Reads pre-extracted CSVs rather than the main DataFrame:
`velocity_data/velocity_{hunt,away}_{mice,roach}.csv`, `distance_data/distance_hunt.csv`,
and `lag_data/head_speed_by_lag.csv`. Trials are binned six at a time into experimental
days. Each panel reports a mixed model of the measure against trial with animal as a
random intercept, fit through `rpy2`. Panels cover mouse and roach speed in each state,
within-trial speed variability, mouse-roach distance, roach distance to arena center, and
head speed computed at lags of 1, 3, 7, and 15 frames (67 to 1000 ms at 15 FPS).

**`Figure1/UMAP_testing/pca_separability.ipynb`**
Tests whether early-training frames are genuinely separable from later frames, rather
than only appearing so in a UMAP projection. Reads
`enriched_mice_roach_yolo_obj_lagged_orientation.pkl`. All statistics are computed in PCA
space on ten components, never on UMAP coordinates, because UMAP distances are not
metric-faithful. The feature set is an explicit allowlist of posture distances between
keypoints, multi-timescale velocities, and mouse-to-object distances and orientations.
Roach-relative features are excluded to avoid circularity. Separability is quantified as
a silhouette score, with a label-permutation null on centroid separation for
significance. The key control is a dropout analysis: day 2 frames are dominated by JMG1,
the slowest learner, so the notebook re-runs the test with that animal removed. The
notebook is written so that the silhouette, not the permutation p-value, decides the
claim, since at this many frames any non-zero difference reaches significance.

### Figure 2, state-dependent kinematics

All three read `polygon.pkl`, the main frame-level DataFrame.

**`Figure2/speed_barplot.ipynb`**
Normalized mouse speed in pursuit, search, and all frames pooled, drawn as letter-value
plots. Compares states three ways, from coarse to fine: a Friedman test and Wilcoxon
post-hocs on per-animal means, a `statsmodels` mixed model, and a frame-level `lmer` in R
with Tukey contrasts and effect sizes. The intermediate `speed_model_df.csv` is written to
disk and read back into the R cells.

**`Figure2/speed_cor.ipynb`**
Per-trial correlation between mouse speed and roach speed, computed only on frames where
an annotator clicked a visible roach (`clicker_roach_isB == 1`) and only across clicked
pairs exactly 15 frames apart, so that both speeds are measured over the same interval.
Reports distributions of signed and absolute correlation for each state, with `lmer`
contrasts and Cohen's d.

**`Figure2/state_proportions.ipynb`**
Frame counts and proportions in each behavioral state, overall and per day. Includes the
checks on how the `tristate` flags behave: how often all three are NaN, how often more
than one is set, and how the `keep` quality flag changes the totals.

### Figure 3, trial duration in the model with and without clutter

**`Figure3/Figure3_toy_model.ipynb`**
Compares how long trials take in the agent-based model when the arena contains
objects against when it is empty. Reads every `trials/*_aug.csv` from six matched
runs with objects and six without, and takes each trial's duration as its highest
turn index plus one. Durations are log-transformed, then compared with
`lmer(log_turns ~ group + (1 | run))` fit through `rpy2`, with an emmeans contrast
between the two groups. Run is the random effect rather than seed, so the six
replicates within a condition are not treated as independent trials. The panel is
a violin plot of raw turn counts with one point per trial and a significance
bracket. This notebook reads model output only; the model itself is in the
separate repository linked above.

### Figure 4, search structure

The three analysis notebooks here depend on `get_entropy.py`, which must sit in
`Figure4/` for the `sys.path.insert` at the top of each notebook to find it.

**`Figure4/XYZ_paths_by_state.ipynb`**
The main triplet analysis. Reads per-trial object-visit sequences from `trial/*.npy` with
matching `trial/*_state.npy` state labels, and the cached
`entropy_metrics_by_state.pkl`. Consecutive visits to the same object are collapsed, so a
triplet is three consecutive visits to distinct-in-sequence objects. The twelve possible
triplets split into returns (X-Y-X) and non-returns (X-Y-Z). Observed frequencies are
z-scored against a 1000-iteration shuffle null computed per animal-day. The model is
`z ~ triplet_class * state + (1 | animal) + (1 | animal_day)`, with emmeans contrasts
within each state, FDR-corrected per-triplet tests against zero, and a three-way
extension adding day to ask whether the bias changes with training. The cell that computes
the metrics is commented out because it takes several minutes; the cached pickle is read
instead.

**`Figure4/XYZ_paths_TOY_MODEL.ipynb`**
The same triplet analysis applied to the agent-based model, for side-by-side comparison.
Reads six matched model runs from `Figure4/047414_handoff/`, each a directory of
`trials/*_aug.csv`. Six runs were chosen to match the six-animal cohort. Trials are grouped
into blocks of six, the model's analogue of a training day. Predator tile codes are mapped
to objects (G to long tube, P to ping-pong balls, O to platform) and split into search and
pursuit by whether the prey is hidden or outside the predator's field of view. The model is
`z ~ triplet_class * state + (1 | seed)`.

**`Figure4/Entropy_analysis.ipynb`**
Entropy of the object-visit sequences, as a summary measure alongside the per-triplet
z-scores. Compares observed entropy against the shuffle null with a paired Wilcoxon at the
animal level, and tracks the proportion of non-return triplets across days with
`lmer(p_xyz ~ day + (1 | animal))`. Also contains the frame and trial accounting used to
check that every animal-day has enough collapsed visits to estimate triplet frequencies.

**`Figure4/model_trajectories.ipynb`**
Draws the gridworld trajectory panels: the arena from `snapshots/prey_capture_config.json`,
then predator and prey paths as time-graded line collections with a small fixed offset so
the two are distinguishable when they occupy the same cell. Panels are contiguous time
windows rather than overlapping tails. Hide-onset events are starred and the capture is
marked. Includes a trial scanner that ranks candidate trials by turn count, hide events,
state switches, and path efficiency, which is how the plotted trials were chosen.

Both model notebooks read simulation output, not the simulator. The code that
produced `047414_handoff/` is at https://github.com/LevensteinLab/prey-capture.

### Figure 5, occupancy relative to prey

**`Figure5/Figure5_experimental_panels_FINAL.ipynb`**
Reads `Figure5/roach_to_boxes.parquet` and the manually clicked roach coordinates in
`JMG{animal}_comb_coords_hb.csv`. Closest object is computed as distance to the YOLO
bounding box, not to the box center, so a mouse touching a long tube is scored as near it
regardless of where along the tube it is.

Roach position comes from the clicked labels rather than the interpolated tracking
column. Annotators clicked a visible-roach label roughly every 15 frames and a hidden
label once per hiding bout, so the interpolated column fills gaps of up to 15,000 frames
and produces artifacts. Only frames with `clicker_roach_isB == 1` are used, with no fill.
The pooled distribution of clicked, visible roach positions becomes a fixed prey
reference per state, mouse occupancy is expressed as a deviation from that reference, and
total mismatch is the L1 distance between the two distributions. Per-object endpoint
contrasts come from `mixedlm('prop ~ C(day_f) * C(object)', groups=animal)` with BH
correction across the four objects. Day 2 roach data is sparse and should not be read as a
per-day estimate.

The second half of the notebook runs the same analysis on the agent-based model, comparing
matched against mismatched conditions across six seed replicates.

### Figure 6, benchmarking the behavior classifier

Scripts rather than notebooks. They compare model architectures for scoring
object-directed behavior from pose features, and produce the balanced-accuracy
comparison panel.

| File | What it does |
|---|---|
| `Figure6/model.py` | Model definitions, the feature list, and the training and evaluation helpers everything else imports |
| `Figure6/trains.py` | Trains every architecture with a single held-out video as the test set |
| `Figure6/train_pairwise.py` | Leave-one-animal-out: six folds, four training animals and one test animal each, so every animal is held out once |
| `Figure6/plot_bal_acc.py` | Reads the saved balanced-accuracy values and draws the comparison figure |

Two labeling schemes are compared. The flat scheme is a single ten-class model over
all object-action combinations plus `no_axn`. The hierarchical scheme is four
models: a general model that decides which object is involved, then one model per
object that decides which action. `combine()` in `model.py` multiplies each
per-object model's probabilities by the general model's probability for that
object, so a hierarchical prediction is a product of two stages rather than a
single decision.

Six architectures are run under both schemes: XGBoost, logistic regression, random
forest, an MLP, a mixture of experts, and a small transformer at two hidden sizes.
XGBoost, logistic regression and random forest take hyperparameters from
`best.json`, which holds the configuration chosen for each of the four hierarchical
positions and for the flat model. The neural models use fixed settings.

Features are the same pose-derived set the rest of the paper uses: inter-keypoint
distances, mouse-to-object distances, head and body orientations to each object,
arena ellipse parameters, head position, and speed at 1, 5, 10, 15, 30 and 45
frames. Each feature is min-max scaled to the unit interval using the training
set's range, clipped, and missing values are set to -2 so the trees can separate
them from real values. The random seed is fixed at 42 throughout.

Performance is reported as balanced accuracy, which weights each behavior class
equally. That matters here because the classes are very unevenly represented, and
plain accuracy would be dominated by `no_axn`. Row-normalized confusion matrices
are saved alongside each score.

**Two things to know before running these.** They expect `training.pkl` and
`best.json` in `Figure6/`. `training.pkl` is the human-annotated training set,
with ground-truth labels under a `truth` column group, and `best.json` is the
output of the hyperparameter sweep. Neither is in this repository; see the data
deposit.

Also, `train_pairwise.py` passes a nested `process_pair` function to
`multiprocessing.Pool.map`. Nested functions cannot be pickled, so the script
fails on the first call unless that function is moved to module scope or the
`Pool` is replaced with a plain loop. The published numbers were produced before
this refactor. Anyone re-running the leave-one-animal-out benchmark will hit it.

### Figure 7, object-directed behavior

**`Figure7/Obj_interactions_figure_FINAL.ipynb`**
Reads `polygon.pkl` and uses the hierarchical XGBoost predictions in
`("XGB", "hierarchical_xgb_pdxn")`: nine labels covering four action types across three
objects. Counts per animal-day-trial are modeled as a binomial GLMM,
`cbind(numer, other) ~ dayf + (1 | animal/dayf)`, with a fallback to `(1 | animal)` when
the nested fit is singular, contrasting day 2 against day 9. BH-FDR is applied across the
nine behaviors within each state. The search-state figure is the main one and pursuit is
supplemental. A coarser version using `("XGB", "axn_prdxn")` pools to three per-object
panels. A commented toggle near the top switches the statistics between the binomial GLMM
and a trial-level Gaussian `lmer`; the binomial GLMM is what the paper reports, since
these are rare-count proportions where a Gaussian model is not appropriate.

## Supporting code that must accompany the notebooks

| File | Needed by | Why |
|---|---|---|
| `Figure4/get_entropy.py` | all three Figure 4 analysis notebooks | provides `animal_day_groups`, `compute_observed_and_random`, `ordered_valid_triplet_indices`, `triplet_labels` |
| `extraction.py` | feature building | produces the lagged-orientation pickle used by the separability notebook |
| `Figure6/model.py` | `trains.py`, `train_pairwise.py` | model classes, feature list, training and scoring helpers |

Without `get_entropy.py` in `Figure4/`, none of the triplet or entropy notebooks will
import.

## Data

The notebooks read a small number of processed files, not raw video.

| File | Used by | Contents |
|---|---|---|
| `polygon.pkl` | Figure 2, Figure 7 | main frame-level DataFrame, MultiIndex columns |
| `capture_times.csv` | Figure 1 | one row per trial, capture latency and outcome |
| `velocity_data/`, `distance_data/`, `lag_data/` | Figure 1 speed | pre-extracted per-trial kinematics |
| `enriched_mice_roach_yolo_obj_lagged_orientation.pkl` | PCA separability | flat-column feature matrix |
| `Figure5/roach_to_boxes.parquet` | Figure 5 | frames with YOLO object boxes and distances |
| `JMG*_comb_coords_hb.csv` | Figure 5 | manually clicked roach coordinates |
| `trial/*.npy`, `trial/*_state.npy` | Figure 4 | per-trial object-visit sequences and state labels |
| `training.pkl`, `best.json` | Figure 6 | annotated training set and chosen hyperparameters |
| `hierarchical_xgb_general.pkl` | provenance | the trained classifier whose predictions are in `polygon.parquet` |
| `entropy_metrics.pkl`, `entropy_metrics_by_state.pkl` | Figure 4 | cached shuffle-null results |
| `Figure4/047414_handoff/` | Figure 4, Figure 5 | agent-based model runs, matched and mismatched |

`polygon.pkl` uses MultiIndex columns, so every column reference is a tuple:
`('basic_info', 'animal')`, `('basic_info', 'day')`, `('basic_info', 'total_trial')`,
`('basic_info', 'frame_idx')`, `('basic_info', 'keep')`, `('tristate', 'hunt')`,
`('post_processing', 'mean_head_x')`, `('roach', 'clicker_roach_isB')`,
`('XGB', 'hierarchical_xgb_pdxn')`, and so on.

The processed data are deposited at Zenodo, doi:10.5281/zenodo.24755664. Download the
archives and unpack them into `data/` at the repository root:

```bash
mkdir -p data && cd data
# download the files from the Zenodo record, then:
for f in *.tar.gz; do tar -xzf "$f"; done
```

Set `PREY_CAPTURE_DATA` if you put them somewhere else.

### A note on the pickles

Several notebooks begin with a shim that aliases `numpy.core` to `numpy._core` so that
pickles written under one numpy version load under another. This is a symptom of pickle
being a poor archival format. For the public deposit, the parquet conversion shown in
`Figure4/Entropy_analysis.ipynb` is preferable, and MultiIndex columns survive the round
trip.

## Statistics

Mixed models are fit in R and called from the notebooks through `rpy2`, either as `%%R`
cell magic or `ro.r()` string blocks. The R side uses `lme4` and `lmerTest` for fitting
and `emmeans` for contrasts. A few simpler models use `statsmodels.mixedlm` in Python
instead. BH-FDR correction is applied in Python with
`statsmodels.stats.multitest.multipletests`.

Singular fits appear in several models, where the animal variance component goes to zero.
This reflects low between-animal variance in that measure and does not invalidate the
fixed effect. Where a nested random structure is singular the code falls back to a simpler
one and records that it did.

You need a working R installation with `lme4`, `lmerTest`, `emmeans`, and `tidyverse`,
plus `rpy2`, for the statistics cells to run. The plotting cells run without R.

## Environment

```bash
conda env create -f environment.yml
conda activate prey_capture
```

## Running the notebooks

These are working analysis notebooks, kept as they were used to produce the figures rather
than rewritten for release. A few consequences worth knowing:

- Cells are not always in execution order. Some notebooks define a variable further down
  than the cell that first uses it. Run the notebook top to bottom once and then re-run
  any cell that failed on the first pass.
- Figure paths in `plt.savefig` point at the original working directories. Change them or
  comment them out.
- The expensive shuffle-null computations in Figure 4 are commented out and the cached
  pickles are read instead. Uncomment them to recompute from scratch.

## Contact

Questions about the code or data: [email]

## License

[MIT, BSD-3-Clause, or whatever the lab uses]
