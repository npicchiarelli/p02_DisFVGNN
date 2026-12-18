import os
from pathlib import Path
import json
import shutil
from glob import glob
import sys
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from data_preparation.mesh_cache import load_mesh_cached
from data_preparation.mesh_dataset import SingleMeshDataset, MultiMeshDataset
from data_preparation.normalization import FeatureNormalizer
from data_preparation.static_graph import save_graph_config, node_features, eig_columns, EIG_K_MAX, CELL_VOLUME_TRANSFORMS
from data_preparation.edge_features import edge_feature_columns, record_edge_vectors, EDGE_ATTR_NAMES
from export_results.saving_of import saving_of
from git_commit import save_git_commit
from mesh2graph.utils import filter_of_time_directories
from models.fvgnn import ANTISYM_MODES, FVSurrogate
from models.msg_regularization import MessageRegularizer
from soap import SOAP
from models.autoregressive_training import rollout

torch.default_dtype = torch.float32


# ── 0. Configuration ──────────────────────────────────────────────────

case_name = "parametric"
# Raw data, FVGNN_DATASET: a directory of ../raw_data, "parametric" (default, the
# dt = 0.005 data since 2026-11-09) or e.g. "parametric_old" (dt = 0.025, what
# every run before then saw). Not the default one: tagged in exp_name with the
# name past "parametric_" (_old), with its own preprocessing cache. case_name
# stays "parametric", the prefix of every run directory (aggregate_seeds.py).
dataset = os.environ.get("FVGNN_DATASET", "parametric")
if not os.path.isdir(os.path.join("../raw_data", dataset)) or not dataset.startswith("parametric"):
    raise ValueError(f"FVGNN_DATASET must be a parametric* directory of ../raw_data, got {dataset!r}")
dataset_tag = "" if dataset == "parametric" else dataset.removeprefix("parametric").lstrip("_")
# The parametric meshes use zeroGradient on (top, bottom, cbores) — the
# analogue of the flange's excluded patch1/patch3 — and fixedValue on
# (sides, holes), which become the boundary nodes of the graph.
excluded_patches = ["top", "bottom", "cbores"]
epochs = 500
history = 1              # number of past timesteps used to predict the next
# FV features: the face-area vector, its magnitude, skewness and
# non-orthogonality on the edges, and the log cell volume on the nodes.
# FVGNN_FV_FEATURES=1 keeps them, 0 keeps only the first 4 (geometry) edge
# features and drops the cell volume (the _nofv runs).
fv_features_env = os.environ.get("FVGNN_FV_FEATURES", "1")
if fv_features_env not in ("0", "1"):
    raise ValueError(f"FVGNN_FV_FEATURES must be '0' or '1', got {fv_features_env!r}")
use_fv_features = fv_features_env == "1"
# Cell-volume node feature, FVGNN_VOL_TRANSFORM: "log" (log V) or "cbrt" (V^(1/3),
# the cell length, the _cbrt runs); see build_static_graph. Needs the FV features.
cell_volume_transform = os.environ.get("FVGNN_VOL_TRANSFORM", "log")
if cell_volume_transform not in CELL_VOLUME_TRANSFORMS:
    raise ValueError(f"FVGNN_VOL_TRANSFORM must be one of {CELL_VOLUME_TRANSFORMS}, "
                     f"got {cell_volume_transform!r}")
if cell_volume_transform != "log" and not use_fv_features:
    raise ValueError("FVGNN_VOL_TRANSFORM=cbrt needs FVGNN_FV_FEATURES=1: "
                     "the _nofv runs have no cell volume")
# Node positions (x, y, z) next to the node type: FVGNN_POS_FEATURES=1 keeps
# them, 0 drops them and keeps only the type (the _nopos runs).
pos_features_env = os.environ.get("FVGNN_POS_FEATURES", "0")
if pos_features_env not in ("0", "1"):
    raise ValueError(f"FVGNN_POS_FEATURES must be '0' or '1', got {pos_features_env!r}")
use_pos_features = pos_features_env == "1"
# Edge vectors, FVGNN_EDGE_VECTORS: 1 keeps d = x_j - x_i and the face-area
# vector Sf (their Cartesian components), 0 drops them and keeps only the
# scalars |d|, |Sf|, skewness and non-orthogonality (the _novec runs), which do
# not change when the mesh is rotated. With no positions (_nopos) the model is
# then rotation-invariant. See data_preparation/edge_features.py.
edge_vectors_env = os.environ.get("FVGNN_EDGE_VECTORS", "1")
if edge_vectors_env not in ("0", "1"):
    raise ValueError(f"FVGNN_EDGE_VECTORS must be '0' or '1', got {edge_vectors_env!r}")
use_edge_vectors = edge_vectors_env == "1"
if not use_edge_vectors and use_pos_features:
    print("Warning: FVGNN_EDGE_VECTORS=0 with FVGNN_POS_FEATURES=1: the node "
          "positions still tell the model the orientation of the mesh.")
# Boundary-node position, "cf" or "point_mean" (legacy); see add_boundary_points.
boundary_pos = os.environ.get("FVGNN_BOUNDARY_POS", "cf")
if boundary_pos not in ("cf", "point_mean"):
    raise ValueError(f"FVGNN_BOUNDARY_POS must be 'cf' or 'point_mean', got {boundary_pos!r}")
residual = True          # predict T^{n+1} = T^n + delta_scale * f(.) instead of T^{n+1}
layer_norm = False       # LayerNorm after encoders, messages and intermediate node updates
# Message-passing depth (FVGNN_MP_LAYERS) and the skip connections on the
# intermediate layers, x <- x + layer(x) (FVGNN_SKIP=1). The skip changes
# nothing with one layer.
n_mp_layers = int(os.environ.get("FVGNN_MP_LAYERS", "2"))
if n_mp_layers < 1:
    raise ValueError(f"FVGNN_MP_LAYERS must be >= 1, got {n_mp_layers}")
skip_env = os.environ.get("FVGNN_SKIP", "0")
if skip_env not in ("0", "1"):
    raise ValueError(f"FVGNN_SKIP must be '0' or '1', got {skip_env!r}")
skip = skip_env == "1"
if skip and n_mp_layers == 1:
    raise ValueError("FVGNN_SKIP=1 needs FVGNN_MP_LAYERS >= 2: one layer has no intermediate layer")
# Antisymmetric messages, m_ji = -m_ij as an FV face flux (FVGNN_ANTISYM): "none"
# (default), "last" (only the final MP layer) or "all" layers; see FVSurrogate.
antisym = os.environ.get("FVGNN_ANTISYM", "none")
if antisym not in ANTISYM_MODES:
    raise ValueError(f"FVGNN_ANTISYM must be one of {ANTISYM_MODES}, got {antisym!r}")
# Linear node update (FVGNN_LINEAR_UPDATE=1): Identity activations in every node
# MLP, the messages stay nonlinear; see FVSurrogate.
linear_update_env = os.environ.get("FVGNN_LINEAR_UPDATE", "0")
if linear_update_env not in ("0", "1"):
    raise ValueError(f"FVGNN_LINEAR_UPDATE must be '0' or '1', got {linear_update_env!r}")
linear_update = linear_update_env == "1"
# ReduceLROnPlateau. It starts stepping only once the message penalty is fully
# ramped in (for every msg_penalty, so the controls share the schedule), and
# watches val MSE * exp(alpha * pen / ref) — see MessageRegularizer.plateau_metric.
# FVGNN_LR_SCHEDULER=1 turns it on, 0 holds the LR at its initial value (the
# _nosched runs).
lr_scheduler_env = os.environ.get("FVGNN_LR_SCHEDULER", "1")
if lr_scheduler_env not in ("0", "1"):
    raise ValueError(f"FVGNN_LR_SCHEDULER must be '0' or '1', got {lr_scheduler_env!r}")
lr_scheduler = lr_scheduler_env == "1"
# Early stopping, only with the scheduler: stop once the LR has trained at
# min_lr for stop_patience epochs without the plateau metric improving by the
# scheduler's own threshold. min_lr = lr0 * 1e-4 (four cuts); without it the
# LR stalls at 3e-9, where the next cut falls under the scheduler's eps. No
# scheduled run so far reached its best val loss at 3e-7 or below.
min_lr = 3e-9
stop_patience = 10

# Message sparsity (models/msg_regularization.py). "none" trains as before and
# only logs per-channel message statistics; "l1" / "hoyer" also fix the
# per-channel message scale after every step, so either one with alpha = 0 is
# the control for the penalty itself. The penalties need layer_norm = False.
# FVGNN_MSG_PENALTY / FVGNN_MSG_ALPHA override the two for sweeps.
msg_penalty = os.environ.get("FVGNN_MSG_PENALTY", "none")   # none | l1 | hoyer
msg_alpha   = float(os.environ.get("FVGNN_MSG_ALPHA", "0"))  # fractional MSE increase per unit of penalty
msg_warmup  = 20         # epochs with the penalty off; l1 takes its reference over the last one
msg_ramp    = 10         # epochs of linear ramp up to the full alpha
if msg_penalty not in MessageRegularizer.KINDS:
    raise ValueError(f"FVGNN_MSG_PENALTY must be one of {MessageRegularizer.KINDS}, got {msg_penalty!r}")

# Scale of the residual increment. By default (FVGNN_DT unset or empty)
# delta_scale = rms(T^{n+1} - T^n) / T_std over the training meshes, so the
# head is O(1). FVGNN_DT=<dt> fixes it to the time step dt [s] given there
# instead (0.005 for parametric, 0.025 for parametric_old), so
# T^{n+1} = T^n + dt * f(.) is an explicit Euler step and the head predicts
# dT/dt in normalized-T units per second (the _dt<dt> runs). Residual only.
dt_env = os.environ.get("FVGNN_DT", "")
fixed_dt = float(dt_env) if dt_env else None
if fixed_dt is not None and not fixed_dt > 0:
    raise ValueError(f"FVGNN_DT must be > 0, got {dt_env!r}")
if fixed_dt is not None and not residual:
    raise ValueError("FVGNN_DT needs residual = True")

# Input noise (Sanchez-Gonzalez et al. 2020): Gaussian noise on the T history
# of every training sample, with the target left at the true T^{n+1}, so the
# model learns to undo a perturbed input as a rollout feeds it one. In units of
# the one-step increment: the std is input_noise * rms(dT) / T_std in
# normalized T (the default delta_scale, even when FVGNN_DT fixes it), so
# FVGNN_NOISE=1 perturbs T^n by as much as a typical T^{n+1} - T^n.
# Validation and test see clean inputs.
input_noise = float(os.environ.get("FVGNN_NOISE", "0"))
if input_noise < 0:
    raise ValueError(f"FVGNN_NOISE must be >= 0, got {input_noise}")

# Laplacian eigenmodes as node features (data_preparation/static_graph.py,
# add_eigenmodes): FVGNN_EIG=<k> appends the first k modes of the case's own
# diffusion operator, with T's BCs, after the other node features; 0 (default)
# leaves them out. They are scale-only normalized. FVGNN_EIG_FLIP=1 flips the
# sign of each mode at random per training sample, as modes are only defined up
# to sign; val/test and rollouts never flip.
n_eig = int(os.environ.get("FVGNN_EIG", "0"))
if not 0 <= n_eig <= EIG_K_MAX:
    raise ValueError(f"FVGNN_EIG must be in 0..{EIG_K_MAX}, got {n_eig}")
eig_flip_env = os.environ.get("FVGNN_EIG_FLIP", "0")
if eig_flip_env not in ("0", "1"):
    raise ValueError(f"FVGNN_EIG_FLIP must be '0' or '1', got {eig_flip_env!r}")
eig_flip = eig_flip_env == "1"
if eig_flip and n_eig == 0:
    raise ValueError("FVGNN_EIG_FLIP=1 needs FVGNN_EIG >= 1")

# Rollout validation: every val_rollout_every epochs, roll the model out for
# val_rollout_steps steps from the start of each val mesh and log the MAE per
# step. The one-step val loss cannot see whether a rollout stays bounded, so
# the checkpoint with the lowest rollout MAE is kept as model_best_rollout.pt
# next to the last-epoch model.pt. Logged only: the scheduler and early stopping
# still follow the one-step val loss.
val_rollout_every = 1
val_rollout_steps = 40

# FVGNN_SEED seeds the weight init and the training loader's shuffle order
# (the mesh split has its own seed below), and writes the run to a seed_<n>
# subdirectory of the experiment directory, so the seeds of one configuration
# sit side by side. Unset → unseeded, written to the experiment directory itself.
train_seed = os.environ.get("FVGNN_SEED")
if train_seed is not None:
    train_seed = int(train_seed)

# Derived, never hand-written: exp_name names the checkpoint directory and is
# parsed back by test_parametric.py, so it must always describe the run that
# actually ran. Building it from the switches above keeps the two in step.
# The _nofv suffix must stay LAST: test_parametric.py recovers the
# edge-feature setup with exp_name.endswith("_nofv"), so any tag appended
# after it would silently be read back as an FV run.
# _cf keeps Cf runs apart from the untagged point_mean ones.
# _vol keeps runs with the cell-volume node feature (every FV run since it was
# added) apart from the older, untagged FV runs without it; _cbrt after it for
# V^(1/3) in place of log V (read back as a whole "_"-separated token), then
# the dataset tag, likewise.
# _nopos and _novec are read back as whole "_"-separated tokens, so their place
# does not matter.
# _mpl<n> for n_mp_layers > 1 (one-layer runs keep their untagged names), _skip
# for the skip connections, which leave no weights to tell them apart.
# _antisymlast / _antisymall for antisymmetric messages on the last / all layers
# (test_parametric.py needs no tag: the checkpoint carries them as buffers).
# _linupdate for the linear node update, likewise carried as a buffer.
# _eig<k> for k Laplacian eigenmodes, _eigflip for their random sign flips; both
# read back as whole tokens. _dt<dt> for delta_scale fixed to FVGNN_DT;
# test_parametric.py needs no tag for it, as the checkpoint carries
# delta_scale as a buffer.
exp_name = (f"history{history}_msg_dim64"
            + ("" if n_mp_layers == 1 else f"_mpl{n_mp_layers}")
            + ("_skip" if skip else "")
            + ("" if antisym == "none" else f"_antisym{antisym}")
            + ("_linupdate" if linear_update else "")
            + ("_layernorm" if layer_norm else "")
            + ("_residual" if residual else "")
            + ("" if lr_scheduler else "_nosched")
            + ("" if msg_penalty == "none" else f"_{msg_penalty}_a{msg_alpha:g}")
            + ("" if input_noise == 0 else f"_noise{input_noise:g}")
            + ("" if n_eig == 0 else f"_eig{n_eig}")
            + ("_eigflip" if eig_flip else "")
            + ("" if fixed_dt is None else f"_dt{fixed_dt:g}")
            + ("_cf" if boundary_pos == "cf" else "")
            + ("_vol" if use_fv_features else "")
            + ("" if cell_volume_transform == "log" else f"_{cell_volume_transform}")
            + (f"_{dataset_tag}" if dataset_tag else "")
            + ("" if use_pos_features else "_nopos")
            + ("" if use_edge_vectors else "_novec")
            + ("" if use_fv_features else "_nofv"))

# The split is over MESHES, not over time: each mesh contributes its full
# time sequence to exactly one of train/val/test. The test meshes are
# geometries the network never sees during training, so the test error
# measures geometric adaptability.
#
# Fixed by name. train/val are exactly those of the earlier runs
# (parametric_history1_mesh_correct_edge_attr, parametric_history1_mesh_nofv),
# in their recorded order, so results compare like for like; model_010/011
# postdate those runs and join their test set. Set to None to draw a random
# split from the fractions and seed below instead — but that redraws the whole
# split whenever a mesh is added.
fixed_split = {
    "train": ["model_002", "model_006", "model_001", "model_008", "model_004", "model_005"],
    "val":   ["model_000", "model_009"],
    "test":  ["model_003", "model_007", "model_010", "model_011"],
}
train_mesh_frac = 0.6
val_mesh_frac   = 0.2
# remainder of the meshes → test
seed = 42

raw_data_dir = "../raw_data"
parametric_dir = os.path.join(raw_data_dir, dataset)
processed_data_dir = Path("../processed_data")
pdata_casename = f"{case_name}_{exp_name}"
run_dir = processed_data_dir / pdata_casename
if train_seed is not None:
    run_dir = run_dir / f"seed_{train_seed}"

# Never overwrite an earlier run: if the directory is taken, write to the
# first free <name>_01, <name>_02, ... next to it. Only the leaf is numbered,
# so the seed_<n> runs of one configuration still share the experiment
# directory. mkdir without exist_ok claims the name atomically, so two runs
# launched together cannot both pick the same one. test_parametric.py
# selects a numbered run with FVGNN_RUN=<i>.
run_dir.parent.mkdir(parents=True, exist_ok=True)
base_name = run_dir.name
i = 0
while True:
    try:
        run_dir.mkdir()
        break
    except FileExistsError:
        i += 1
        run_dir = run_dir.parent / f"{base_name}_{i:02d}"
print(f"Seed: {train_seed}, writing to {run_dir}")

pred_dir  = os.path.join(run_dir, "predictions")
error_dir = os.path.join(run_dir, "errors")

os.makedirs(pred_dir, exist_ok=True)
os.makedirs(error_dir, exist_ok=True)

checkpoint_dir = run_dir / "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)
save_git_commit(checkpoint_dir)

# Parsed meshes, shared with test_parametric.py (data_preparation/mesh_cache.py).
# Clear the directory after changing the raw data.
use_cache = True
# Its keys hold the mesh name, not the dataset, so each dataset has its own.
preproc_cache_dir = processed_data_dir / f"{dataset}_preproc_cache"


# ── 1. Split the meshes into train / val / test ─────────────────────────────

case_dirs = sorted(glob(os.path.join(parametric_dir, "model_*")))
case_dirs = [d for d in case_dirs if os.path.isdir(d)]
n_meshes = len(case_dirs)
if n_meshes == 0:
    raise RuntimeError(f"No model_* cases found in {parametric_dir}")

def names_of(idxs):
    return [os.path.basename(case_dirs[i]) for i in idxs]

if fixed_split is not None:
    by_name = {os.path.basename(d): i for i, d in enumerate(case_dirs)}
    listed = fixed_split["train"] + fixed_split["val"] + fixed_split["test"]
    missing = [m for m in listed if m not in by_name]
    if missing:
        raise RuntimeError(f"fixed_split names meshes that are not in {parametric_dir}: {missing}")
    if len(set(listed)) != len(listed):
        raise RuntimeError("fixed_split puts a mesh in more than one of train/val/test")
    train_mesh_idx = [by_name[m] for m in fixed_split["train"]]
    val_mesh_idx   = [by_name[m] for m in fixed_split["val"]]
    test_mesh_idx  = [by_name[m] for m in fixed_split["test"]]
    unused = sorted(set(by_name) - set(listed))
    print(f"Found {n_meshes} parametric meshes. Using fixed_split"
          + (f" (not used: {unused}):" if unused else ":"))
else:
    perm = torch.randperm(n_meshes, generator=torch.Generator().manual_seed(seed)).tolist()
    n_train = round(n_meshes * train_mesh_frac)
    n_val   = round(n_meshes * val_mesh_frac)

    train_mesh_idx = perm[:n_train]
    val_mesh_idx   = perm[n_train:n_train + n_val]
    test_mesh_idx  = perm[n_train + n_val:]
    print(f"Found {n_meshes} parametric meshes. Random split over geometry:")

print(f"  train meshes ({len(train_mesh_idx)}): {names_of(train_mesh_idx)}")
print(f"  val   meshes ({len(val_mesh_idx)}): {names_of(val_mesh_idx)}")
print(f"  test  meshes ({len(test_mesh_idx)}): {names_of(test_mesh_idx)}")

# By name, not index: randperm depends on n_meshes, so adding a mesh redraws
# the whole split rather than appending to it.
split_record = {
    "n_meshes": n_meshes,
    "train": names_of(train_mesh_idx),
    "val":   names_of(val_mesh_idx),
    "test":  names_of(test_mesh_idx),
}
if fixed_split is None:   # seed and fractions only describe a random draw
    split_record.update(seed=seed, train_mesh_frac=train_mesh_frac,
                        val_mesh_frac=val_mesh_frac)
split_path = checkpoint_dir / "mesh_split.json"
with open(split_path, "w") as fh:
    json.dump(split_record, fh, indent=2)
print(f"  split saved to {split_path}")
save_graph_config(checkpoint_dir, boundary_pos, excluded_patches, cell_volume=use_fv_features,
                  n_eig=n_eig, cell_volume_transform=cell_volume_transform, dataset=dataset)
record_edge_vectors(checkpoint_dir, use_edge_vectors)
edge_cols = edge_feature_columns(use_fv_features, use_edge_vectors)
print(f"Edge features: {[EDGE_ATTR_NAMES[c] for c in edge_cols]}")


# ── 2. Load every mesh's data ───────────────────────────────────────────────

static_graphs = []
T_sequences   = []
for case_dir in case_dirs:
    name = os.path.basename(case_dir)
    print(f"Loading {name} ...")
    g, T = load_mesh_cached(case_dir, excluded_patches, boundary_pos,
                            preproc_cache_dir, use_cache=use_cache,
                            cell_volume_transform=cell_volume_transform)
    # all 10, d and |d| only under _nofv, without d and Sf under _novec
    g.edge_attr = g.edge_attr[:, edge_cols]
    # node type, + cell volume unless no-FV, + positions unless _nopos, + n_eig modes
    g.node_attr = node_features(g, use_fv_features, use_pos_features, n_eig)
    static_graphs.append(g)
    T_sequences.append(T)
    print(f"  static graph node_attr: {tuple(g.node_attr.shape)}, "
          f"edge_attr: {tuple(g.edge_attr.shape)}, T sequence: {tuple(T.shape)}")


# ── 3. Fit a single normalizer on the TRAINING meshes only ──────────────────
# Statistics come exclusively from training geometries to avoid leaking
# anything about the held-out val/test meshes. Every SingleMeshDataset then
# shares this normalizer.

# The eigenmode columns (last n_eig) are scale-only: no mean subtracted.
eig_cols = eig_columns(static_graphs[0].node_attr.shape[1], n_eig)
normalizer = FeatureNormalizer()
normalizer.fit(
    T_train=torch.cat([T_sequences[i].reshape(-1) for i in train_mesh_idx], dim=0),
    edge_attr=torch.cat([static_graphs[i].edge_attr for i in train_mesh_idx], dim=0),
    node_attr=torch.cat([static_graphs[i].node_attr for i in train_mesh_idx], dim=0),
    node_scale_only=eig_cols,
)
normalizer.save(os.path.join(checkpoint_dir, "normalizer.pt"))

# Size of the one-step increment in normalized-T units, from the training
# meshes only. The residual model multiplies its output by this, so the head
# stays O(1) while predicting a change that is a small fraction of T_std.
# Differenced per mesh: the concatenated T above would mix meshes.
sq_sum, n_incr = 0.0, 0
for i in train_mesh_idx:
    dT = (T_sequences[i][1:] - T_sequences[i][:-1]).double()
    sq_sum += dT.pow(2).sum().item()
    n_incr += dT.numel()
delta_scale_rms = (sq_sum / n_incr) ** 0.5 / normalizer.T_std.item()
print(f"rms(dT) / T_std = {delta_scale_rms:.4e}")

if fixed_dt is not None:
    delta_scale = fixed_dt
    print(f"delta_scale = FVGNN_DT = {delta_scale:g} s "
          f"(rms(dT) / T_std / dt = {delta_scale_rms / fixed_dt:.4e}: the typical head output)")
    # Only a warning: the value is the caller's choice. The spacing of the
    # time directories is the step between T^n and T^{n+1} in the data.
    steps = np.concatenate([np.diff([float(t) for t in filter_of_time_directories(d)])
                            for d in case_dirs])
    if not np.allclose(steps, fixed_dt, rtol=1e-6, atol=0):
        print(f"Warning: FVGNN_DT={fixed_dt:g} but the time directories of "
              f"{parametric_dir} are spaced by [{steps.min():.6g}, {steps.max():.6g}]")
else:
    delta_scale = delta_scale_rms
    print(f"delta_scale = rms(dT) / T_std = {delta_scale:.4e}")

# ── 4. Build datasets ───────────────────────────────────────────────────────
# Each mesh uses its FULL time sequence (split_indices=None → all valid
# samples). Train/val meshes are wrapped into MultiMeshDatasets.

def make_ds(mesh_i, train=False):
    # Only training samples flip the eigenmode signs (FVGNN_EIG_FLIP)
    return SingleMeshDataset(
        T_sequences[mesh_i], static_graphs[mesh_i], normalizer, history,
        sign_flip_cols=eig_cols if (train and eig_flip) else (),
    )

train_ds = MultiMeshDataset([make_ds(i, train=True) for i in train_mesh_idx])
val_ds   = MultiMeshDataset([make_ds(i) for i in val_mesh_idx])

n_test_samples = sum(len(T_sequences[i]) - history for i in test_mesh_idx)
print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, "
      f"Test samples: {n_test_samples}, "
      f"Total: {len(train_ds) + len(val_ds) + n_test_samples}")

# pin_memory speeds host→GPU copies; persistent_workers keeps the worker
# pool alive across all epochs instead of re-forking it every epoch.
num_workers = 4
loader_kwargs = dict(
    batch_size=2,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=num_workers > 0,
)
train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)

# ── 5. Model & optimiser ────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# FVGNN_REQUIRE_CUDA=1 turns the silent CPU fallback into an error.
if device.type != "cuda" and os.environ.get("FVGNN_REQUIRE_CUDA") == "1":
    raise RuntimeError("FVGNN_REQUIRE_CUDA=1 but CUDA is not available")
# Feature dimensions are identical across meshes; take them from the first.
in_node_feat  = history + static_graphs[0].node_attr.shape[1]  # T history + node type (+ volume, position, eigenmodes)
in_edge_feat  = static_graphs[0].edge_attr.shape[1]            # 10; 4 under _nofv or _novec

if train_seed is not None:
    # Right before the model: the init, and through the train loader's sampler
    # every epoch's shuffle order, are drawn from the global RNG after this.
    torch.manual_seed(train_seed)
model_kwargs = dict(
    in_node_feat=in_node_feat,
    in_edge_feat=in_edge_feat,
    msg_dim=64,
    hidden_dim=64,
    mlp_hidden=128,
    out_dim=1,
    n_mp_layers=n_mp_layers,  # message passing depth
    residual=residual,
    history=history,
    delta_scale=delta_scale,
    layer_norm=layer_norm,
    skip=skip,
    antisym=antisym,
    linear_update=linear_update,
)
model = FVSurrogate(**model_kwargs).to(device)

print(f"Model initialized with parameters: {sum(p.numel() for p in model.parameters()):4e}")

optimizer = SOAP(model.parameters(), lr=3e-3)
scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, min_lr=min_lr)
             if lr_scheduler else None)

msg_reg = MessageRegularizer(model, kind=msg_penalty, alpha=msg_alpha,
                             warmup=msg_warmup, ramp=msg_ramp)

# ── 6. Training loop ────────────────────────────────────────────────────────
train_losses = []   # MSE only, comparable with val and with unpenalised runs
val_losses   = []
lrs          = []   # LR each epoch trained at
floor_bad    = 0    # epochs trained at min_lr without improvement
stop_epoch   = None # last epoch trained, if stopped early

# Rollout validation (see val_rollout_every): per logged epoch, the MAE [K] of
# each val mesh at each step, and the best mean MAE so far.
val_rollout_ds     = [make_ds(i) for i in val_mesh_idx]
val_rollout_epochs = []
val_rollout_mae    = []   # (n_logged, n_val_meshes, val_rollout_steps)
best_rollout       = {"epoch": None, "mae": float("inf")}
# Wall time [s] of each epoch: the training pass alone, and the whole epoch
# (training, validation, rollout validation). The .item() calls synchronise
# with the GPU, so both include the GPU work.
epoch_train_times = []
epoch_times       = []

# The noise is drawn on the GPU, from the CUDA generator: the CPU one, which
# draws the initial weights and every epoch's shuffle order, then makes the
# same draws as in a noise-free run, so seed n starts and shuffles exactly as
# seed n of its noise-free control. (On the CPU fallback the two would share
# a generator and that pairing would be lost.)
noise_std = input_noise * delta_scale_rms

pbar = tqdm(range(epochs), desc="Training")
for epoch in pbar:
    t_epoch = time.perf_counter()
    model.train()
    total_loss = 0.0
    for batch in train_loader:
        batch = batch.to(device)
        if noise_std > 0:
            # T history only, not the node type (or positions) after it. The
            # residual model adds its increment to this noisy T^n, so matching
            # the clean target means undoing the noise.
            batch.x[:, :history] += noise_std * torch.randn(
                batch.x.shape[0], history, device=batch.x.device)
        optimizer.zero_grad()
        pred = model(batch)                    # (batch_N,)
        mse = torch.nn.functional.mse_loss(pred, batch.y)
        loss = msg_reg.loss(mse, epoch)        # + message penalty once it ramps in
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        msg_reg.after_step()                   # message stats, per-channel scale fix
        total_loss += mse.item()
    train_loss = total_loss / len(train_loader)
    train_losses.append(train_loss)
    epoch_train_times.append(time.perf_counter() - t_epoch)
    msg_stats = msg_reg.end_epoch(epoch)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            pred = model(batch)
            val_loss += torch.nn.functional.mse_loss(pred, batch.y).item()

    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    lrs.append(optimizer.param_groups[0]["lr"])

    # Rollout validation, and the best-rollout checkpoint. A rollout that
    # overflows gives nan, which never counts as best.
    if epoch % val_rollout_every == 0 or epoch == epochs - 1:
        maes = []
        for ds in val_rollout_ds:
            T_p, T_t = rollout(model, ds, device=device, n_steps=val_rollout_steps)
            maes.append((T_p - T_t).abs().mean(1).numpy())
        maes = np.stack(maes)
        val_rollout_epochs.append(epoch)
        val_rollout_mae.append(maes)
        rollout_score = float(maes.mean())
        if rollout_score < best_rollout["mae"]:
            best_rollout = {"epoch": epoch, "mae": rollout_score}
            torch.save(model.state_dict(), checkpoint_dir / "model_best_rollout.pt")
    if scheduler is not None and msg_reg.ramp(epoch) == 1.0:
        metric = msg_reg.plateau_metric(val_loss)
        best_before = scheduler.best
        scheduler.step(metric)
        # step moves best only when the metric beats it by the scheduler's threshold
        improved = scheduler.best != best_before
        # lrs[-1], not the LR after the step: the epoch that brings the cut
        # to min_lr still trained above it
        at_floor = lrs[-1] <= min_lr * (1 + 1e-6)
        floor_bad = floor_bad + 1 if at_floor and not improved else 0
    epoch_times.append(time.perf_counter() - t_epoch)
    pbar.set_postfix({"train_loss": f"{train_loss:.4e}", "val_loss": f"{val_loss:.4e}",
                      "val_roll_MAE": f"{val_rollout_mae[-1].mean():.3g}",
                      "PR": f"{msg_stats['pr']:.1f}"})
    if floor_bad >= stop_patience:
        stop_epoch = epoch
        print(f"\nEarly stop after epoch {epoch}: {stop_patience} epochs at LR "
              f"{min_lr:.0e} without improvement")
        break

np.save(os.path.join(checkpoint_dir, "train_losses.npy"), train_losses)
np.save(os.path.join(checkpoint_dir, "val_losses.npy"), val_losses)
np.save(os.path.join(checkpoint_dir, "lrs.npy"), lrs)
np.save(checkpoint_dir / "epoch_train_times.npy", epoch_train_times)
np.save(checkpoint_dir / "epoch_times.npy", epoch_times)
with open(checkpoint_dir / "early_stop.json", "w") as fh:
    json.dump({"enabled": lr_scheduler, "min_lr": min_lr, "stop_patience": stop_patience,
               "max_epochs": epochs, "stop_epoch": stop_epoch}, fh, indent=2)
msg_reg.save(os.path.join(checkpoint_dir, "msg_reg_log.npz"))
torch.save(model.state_dict(), os.path.join(checkpoint_dir, "model.pt"))
np.save(checkpoint_dir / "val_rollout_mae.npy", np.stack(val_rollout_mae))
np.save(checkpoint_dir / "val_rollout_epochs.npy", np.array(val_rollout_epochs))
with open(checkpoint_dir / "val_rollout.json", "w") as fh:
    json.dump({"every": val_rollout_every, "steps": val_rollout_steps,
               "val_meshes": names_of(val_mesh_idx), "input_noise": input_noise,
               "fixed_dt": fixed_dt, "delta_scale": delta_scale,
               "delta_scale_rms": delta_scale_rms,
               "best_epoch": best_rollout["epoch"], "best_mae": best_rollout["mae"]},
              fh, indent=2)
print(f"best val rollout MAE {best_rollout['mae']:.4g} K at epoch {best_rollout['epoch']}"
      f" ({val_rollout_steps} steps, mean over {len(val_rollout_ds)} val meshes)")

# ── 7. Testing and rollout on the held-out (unseen) meshes ──────────────────

model.eval()
all_mae, all_mse = [], []

# The best-rollout checkpoint is rolled out on the test meshes too
# (rollout_mae_best_<mesh>.npy); everything else below is the last-epoch model.
# None if every val rollout overflowed. A fresh model, not a copy: the copy
# would carry the message hooks MessageRegularizer put on this one.
best_model = None
if best_rollout["epoch"] is not None:
    best_model = FVSurrogate(**model_kwargs).to(device)
    best_model.load_state_dict(torch.load(checkpoint_dir / "model_best_rollout.pt",
                                          map_location=device))
    best_model.eval()

for mesh_i in test_mesh_idx:
    case_dir = case_dirs[mesh_i]
    name = os.path.basename(case_dir)
    test_ds = make_ds(mesh_i)
    if len(test_ds) == 0:
        print(f"[{name}] no test samples, skipping.")
        continue

    # Per-mesh output directories (each mesh has its own geometry).
    case_pred_dir  = os.path.join(pred_dir, name)
    case_error_dir = os.path.join(error_dir, name)
    os.makedirs(case_pred_dir, exist_ok=True)
    os.makedirs(case_error_dir, exist_ok=True)

    # .foam placeholders so ParaView can open predictions and errors.
    Path(Path(case_pred_dir)  / f'{name}_predictions.foam').touch()
    Path(Path(case_error_dir) / f'{name}_errors.foam').touch()
    for of_dir in ['system', 'constant']:
        shutil.copytree(os.path.join(case_dir, of_dir), os.path.join(case_pred_dir, of_dir), dirs_exist_ok=True)
        shutil.copytree(os.path.join(case_dir, of_dir), os.path.join(case_error_dir, of_dir), dirs_exist_ok=True)

    preds, trues = [], []
    times = filter_of_time_directories(case_dir)
    test_times = times[:len(test_ds)]   # full sequence: window-start time per sample

    start_time = time.time()
    for i in range(len(test_ds)):
        batch = test_ds[i].to(device)
        with torch.no_grad():
            pred = model(batch)
        preds.append(pred.cpu())
        trues.append(batch.y.cpu())
    elapsed_time = time.time() - start_time
    print(f"[{name}] inference on {len(test_ds)} samples took {elapsed_time:.2f}s, "
          f"avg {elapsed_time/len(test_ds):.4f}s/sample")

    T_pred_norm = torch.stack(preds, dim=0)              # (n_test, N)
    T_true_norm = torch.stack(trues, dim=0)              # (n_test, N)

    T_pred = test_ds.norm.inverse_transform_T(T_pred_norm)
    T_true = test_ds.norm.inverse_transform_T(T_true_norm)

    T_pred_rollout, T_true_rollout = rollout(model, test_ds, device=device)

    rollout_mae = torch.mean(torch.abs(T_pred_rollout - T_true_rollout), dim=1)
    np.save(os.path.join(checkpoint_dir, f"rollout_mae_{name}.npy"), rollout_mae.cpu().numpy())
    if best_model is not None:
        T_b, T_tb = rollout(best_model, test_ds, device=device)
        np.save(checkpoint_dir / f"rollout_mae_best_{name}.npy",
                (T_b - T_tb).abs().mean(1).numpy())

    mae = torch.mean(torch.abs(T_pred - T_true)).item()
    mse = torch.mean((T_pred - T_true) ** 2).item()
    all_mae.append(mae)
    all_mse.append(mse)
    print(f"[{name}] Test MAE: {mae:.6e} | Test MSE: {mse:.6e}")

    print(f"[{name}] Saving results to OpenFOAM fields...")
    saver = saving_of([".", "-case", case_dir])

    for i, t in enumerate(test_times):
        pred_time = os.path.join(case_pred_dir, t)
        err_time  = os.path.join(case_error_dir, t)
        os.makedirs(pred_time, exist_ok=True)
        os.makedirs(err_time, exist_ok=True)

        saver.setScalarField(T_pred[i].numpy(), [0, 0, 0, 1, 0, 0, 0])
        saver.exportScalarField(t, case_pred_dir, "T")
        saver.setScalarField(T_pred_rollout[i].numpy(), [0, 0, 0, 1, 0, 0, 0])
        saver.exportScalarField(t, case_pred_dir, "T_r")
        saver.setScalarField(torch.abs(T_pred[i] - T_true[i]).numpy(), [0, 0, 0, 1, 0, 0, 0])
        saver.exportScalarField(t, case_error_dir, "T")
        saver.setScalarField(torch.abs(T_pred_rollout[i] - T_true_rollout[i]).numpy(), [0, 0, 0, 1, 0, 0, 0])
        saver.exportScalarField(t, case_error_dir, "T_r")

if all_mae:
    print(f"\nMean Test MAE over {len(all_mae)} unseen meshes: {np.mean(all_mae):.6e}")
    print(f"Mean Test MSE over {len(all_mse)} unseen meshes: {np.mean(all_mse):.6e}")
