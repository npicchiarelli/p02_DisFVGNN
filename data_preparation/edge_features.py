"""Which edge features a model takes.

build_static_graph writes the full 10-column edge_attr:

    0-2  d = x_j - x_i      (source -> target)
    3    |d|
    4-6  Sf                 (oriented source -> target)
    7    |Sf|
    8    skewness
    9    non-orthogonality  (cos of the angle between Sf and d)

Columns 0-2 and 4-6 are Cartesian components, so they change when the mesh is
rotated; the other four are scalars of the geometry and do not. A model fed only
those (and no node positions) is invariant to rotations of the mesh.

Kept out of static_graph.py on purpose: mesh_cache.code_key() hashes that file,
so any edit there invalidates every preprocessing cache, though the cached
graphs (always the full edge_attr) are the same.
"""

import json
import os

from .static_graph import GRAPH_CONFIG

EDGE_ATTR_NAMES = ("d_x", "d_y", "d_z", "|d|", "Sf_x", "Sf_y", "Sf_z", "|Sf|",
                   "skewness", "non_orth")
VECTOR_COLUMNS = (0, 1, 2, 4, 5, 6)   # d and Sf: change with the orientation
N_GEOMETRY = 4                        # d, |d|: what a no-FV (_nofv) run keeps


def edge_feature_columns(fv_features: bool, edge_vectors: bool) -> list:
    """The edge_attr columns a model takes. fv_features=False keeps the geometry
    columns only (d, |d|); edge_vectors=False drops d and Sf, keeping |d|, |Sf|,
    skewness and non-orthogonality (just |d| without the FV features)."""
    cols = range(len(EDGE_ATTR_NAMES)) if fv_features else range(N_GEOMETRY)
    return [c for c in cols if edge_vectors or c not in VECTOR_COLUMNS]


def record_edge_vectors(checkpoint_dir, edge_vectors: bool):
    """Add edge_vectors to the graph_config.json save_graph_config wrote."""
    path = os.path.join(checkpoint_dir, GRAPH_CONFIG)
    with open(path) as fh:
        cfg = json.load(fh)
    cfg["edge_vectors"] = edge_vectors
    with open(path, "w") as fh:
        json.dump(cfg, fh, indent=2)


def edge_vectors_of(graph_config: dict) -> bool:
    """edge_vectors of a load_graph_config dict; True for the checkpoints older
    than the option, which all took d and Sf."""
    return graph_config.get("edge_vectors", True)
