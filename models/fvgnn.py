import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


def widths_from_state_dict(state) -> dict:
    """hidden_dim, msg_dim, mlp_hidden, n_mp_layers and skip of the FVSurrogate
    a state_dict was saved from, as keyword arguments for its constructor."""
    return dict(
        hidden_dim=state["node_encoder.weight"].shape[0],
        msg_dim=state["mp_layers.0.msg_fnc.6.weight"].shape[0],
        mlp_hidden=state["mp_layers.0.msg_fnc.0.weight"].shape[0],
        n_mp_layers=1 + max(int(k.split(".")[1]) for k in state if k.startswith("mp_layers.")),
        # the skip connections have no weights: their buffer marks the checkpoint
        skip="latent_skip" in state,
        # Identity activations have no weights either: a buffer marks them
        linear_update="linear_update" in state,
        # likewise the antisymmetric messages: a buffer on each antisym layer
        antisym=_antisym_from_state_dict(state),
    )


ANTISYM_MODES = ("none", "last", "all")


def _antisym_from_state_dict(state) -> str:
    """"none", "last" or "all": which MP layers of a saved FVSurrogate had
    antisymmetric messages, from their `mp_layers.<k>.antisym` buffers."""
    n = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("mp_layers."))
    on = [f"mp_layers.{k}.antisym" in state for k in range(n)]
    if all(on):
        return "all"
    if on[-1] and not any(on[:-1]):
        return "last"
    if not any(on):
        return "none"
    raise ValueError(f"antisymmetric messages on layers {on}: not a mode of {ANTISYM_MODES}")


def reverse_edge_index(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """(E,) index of the reverse edge j->i of every directed edge i->j.

    Vectorised, so it runs on the GPU at every forward pass (message_probe's
    paired_edge_index does the same with a Python dict). Raises if an edge has
    no reverse, e.g. a graph built with boundary_edge_dir "source" or "sink",
    or if an edge appears twice, which would make its reverse ambiguous.
    """
    src, dst = edge_index
    key = src * num_nodes + dst          # int64: fine up to ~3e9 nodes
    rkey = dst * num_nodes + src
    order = torch.argsort(key)
    sorted_key = key[order]
    if sorted_key.numel() > 1 and bool((sorted_key[1:] == sorted_key[:-1]).any()):
        raise ValueError("antisymmetric messages need each directed edge once, "
                         "but edge_index has duplicates")
    pos = torch.searchsorted(sorted_key, rkey).clamp(max=key.numel() - 1)
    rev = order[pos]
    if not bool((key[rev] == rkey).all()):
        raise ValueError("antisymmetric messages need every edge i->j paired with "
                         "j->i (boundary_edge_dir='both'), but some have no reverse")
    return rev


class FiniteVolumeGraphNet(MessagePassing):
    """
    Graph Network for FV mesh surrogate.

    Message:  m_ij = f_msg( x_i || x_j || e_ij )
              or, with antisym=True,
              m_ij = 1/2 ( f_msg(x_i || x_j || e_ij) - f_msg(x_j || x_i || e_ji) )
    Aggregate: M_i = sum_j m_ij
    Update:   x_i' = f_node( x_i || M_i )

    Args:
        n_f      : node feature size  (history + n_static_node_feat)
        e_f      : edge feature size  (10: d_vec, |d|, S_vec, |S|, skew, non_orth)
        msg_dim  : output size of the message function
        out_dim  : output size per node (1 if predicting scalar T)
        hidden   : width of all hidden layers
        aggr     : aggregation scheme — 'add' mirrors FV flux summation
        activation: nonlinearity
        linear_update: Identity activations in the node MLP, so the update is
                   linear (affine) in x_i and M_i; the message MLP keeps
                   `activation`
        msg_norm : LayerNorm on each message, before aggregation
        node_norm: LayerNorm on the updated node features (off when out_dim is
                   the decoded field)
        antisym  : antisymmetric messages, m_ji = -m_ij, as an FV face flux:
                   every message leaving a node arrives at its neighbour with
                   the opposite sign, so the aggregated messages sum to zero
                   over the graph. Upwinding is still possible, as e_ji is not
                   e_ij (S_f and phi flip sign). forward then needs `rev`, the
                   index of every edge's reverse (reverse_edge_index).
    """

    def __init__(
        self,
        n_f: int,
        e_f: int,
        msg_dim: int,
        out_dim: int,
        hidden: int = 128,
        aggr: str = 'add',
        activation=nn.ReLU,
        msg_norm: bool = False,
        node_norm: bool = False,
        antisym: bool = False,
        linear_update: bool = False,
    ):
        super().__init__(aggr=aggr)

        # LayerNorm strips each vector's mean and scale, two degrees of freedom:
        # a width-1 output becomes a constant, a width-2 one takes two values.
        if msg_norm and msg_dim <= 2:
            raise ValueError(f"msg_norm needs msg_dim > 2, got {msg_dim}")
        if node_norm and out_dim <= 2:
            raise ValueError(f"node_norm needs out_dim > 2, got {out_dim}")

        # message MLP: takes sender, receiver, and edge features
        self.msg_fnc = nn.Sequential(
            nn.Linear(2 * n_f + e_f, hidden),
            activation(),
            nn.Linear(hidden, hidden),
            activation(),
            nn.Linear(hidden, hidden),
            activation(),
            nn.Linear(hidden, msg_dim),
        )
        # Identity when off adds no state_dict keys, so checkpoints trained
        # without LayerNorm still load.
        self.msg_norm = nn.LayerNorm(msg_dim) if msg_norm else nn.Identity()

        # node update MLP: takes current node features + aggregated messages
        # Identity keeps the layer indices, so node_fnc's state_dict keys are
        # the same either way
        node_act = nn.Identity if linear_update else activation
        self.node_fnc = nn.Sequential(
            nn.Linear(n_f + msg_dim, hidden),
            node_act(),
            nn.Linear(hidden, hidden),
            node_act(),
            nn.Linear(hidden, hidden),
            node_act(),
            nn.Linear(hidden, out_dim),
        )
        self.node_norm = nn.LayerNorm(out_dim) if node_norm else nn.Identity()

        # No weights: the buffer marks a checkpoint trained with antisymmetric
        # messages (widths_from_state_dict), as latent_skip does for skip.
        self.is_antisym = antisym
        if antisym:
            self.register_buffer("antisym", torch.tensor(True))

    def forward(self, x, edge_index, edge_attr, rev=None):
        # x         : (N, n_f)
        # edge_index: (2, E)
        # edge_attr : (E, e_f)
        # rev       : (E,) reverse of every edge, needed with antisym
        if self.is_antisym and rev is None:
            raise ValueError("antisymmetric messages need rev = reverse_edge_index(edge_index, N)")
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, rev=rev)

    def message(self, x_i, x_j, edge_attr, rev):
        # x_i, x_j  : (E, n_f)  — receiver and sender features
        # edge_attr  : (E, e_f)
        tmp = torch.cat([x_i, x_j, edge_attr], dim=1)   # (E, 2*n_f + e_f)
        m = self.msg_norm(self.msg_fnc(tmp))              # (E, msg_dim)
        if self.is_antisym:
            # m[rev] on edge i->j is f_msg(x_j || x_i || e_ji), the raw message
            # of its reverse. The LayerNorm comes before this: LN(-v) != -LN(v)
            # once its bias is nonzero, so after it would break m_ji = -m_ij.
            m = 0.5 * (m - m[rev])
        return m

    def update(self, aggr_out, x=None):
        # aggr_out: (N, msg_dim) — aggregated messages at each node
        tmp = torch.cat([x, aggr_out], dim=1)            # (N, n_f + msg_dim)
        return self.node_norm(self.node_fnc(tmp))         # (N, out_dim)


class FVSurrogate(nn.Module):
    """
    Stacked FiniteVolumeGraphNet layers.
    All intermediate layers operate in latent space (hidden_dim → hidden_dim).
    The final layer projects to out_dim (1 for scalar T).

    The input node features are first lifted to hidden_dim by a linear encoder,
    so every MP layer sees the same feature size.
    Edge features are encoded once and reused at every layer.

    With residual=True the network predicts the increment and the model adds it
    back itself:  T^{n+1} = T^n + delta_scale * f(...). The output is still the
    normalized T^{n+1}, so targets, loss, rollout and evaluation are unchanged.

    With layer_norm=True a LayerNorm follows both encoders, every message MLP
    and every intermediate node MLP, as in MeshGraphNets. The last node MLP is
    left plain: it decodes T, and a LayerNorm over one feature is a constant.

    With linear_update=True every node MLP has Identity activations, so each
    update is affine in [x_i | M_i]; the messages stay nonlinear. With
    antisym and residual this makes the last update T^n + affine(x_i, M_i):
    sum_i M_i = 0, but T is exactly conserved only if the node features'
    part sums to zero too. The LayerNorms of layer_norm=True stay nonlinear.

    With skip=True every intermediate MP layer adds its output to its input,
    x <- x + layer(x), as in MeshGraphNets. The last layer maps to out_dim and
    has none. Nothing changes with n_mp_layers=1.

    antisym makes the messages antisymmetric, m_ji = -m_ij (see
    FiniteVolumeGraphNet): "none", "last" (only the final layer, whose message
    is aggregated into the node update that outputs T) or "all" layers. It
    needs every edge paired with its reverse (boundary_edge_dir="both").

    mlp_hidden is the width of the message and node MLPs, hidden_dim by
    default. It exists for the checkpoints trained before hidden_dim reached
    the MLPs: those were built with hidden_dim=64 but got the 128-wide MLPs of
    FiniteVolumeGraphNet's default. Rebuild a checkpoint with
    widths_from_state_dict rather than from the training script's hidden_dim.
    """

    def __init__(
        self,
        in_node_feat: int,     # history + n_static_node_feat
        in_edge_feat: int,     # 10
        hidden_dim: int = 128,
        msg_dim: int = 128,
        mlp_hidden: int | None = None,   # None → hidden_dim
        out_dim: int = 1,
        n_mp_layers: int = 6,
        aggr: str = 'add',
        residual: bool = False,
        history: int = 1,          # T^n is column history-1 of data.x (residual only)
        delta_scale: float = 1.0,  # rms(T^{n+1} - T^n) / T_std (residual only)
        layer_norm: bool = False,
        skip: bool = False,        # x <- x + layer(x) on the intermediate MP layers
        linear_update: bool = False,  # Identity activations in every node MLP
        antisym: str = "none",     # antisymmetric messages on "none", "last" or "all" layers
    ):
        super().__init__()

        if antisym not in ANTISYM_MODES:
            raise ValueError(f"antisym must be one of {ANTISYM_MODES}, got {antisym!r}")

        if residual and out_dim != 1:
            raise ValueError("residual=True adds the output to T^n, so out_dim must be 1")
        if mlp_hidden is None:
            mlp_hidden = hidden_dim
        self.residual = residual
        self.history = history
        if residual:
            # A buffer, not a plain attribute: it is saved with the weights, and
            # loading an absolute-T checkpoint into a residual model (or the
            # reverse) fails on the missing/unexpected key instead of silently.
            # Loaders need not know the value — load_state_dict restores it.
            self.register_buffer("delta_scale", torch.tensor(float(delta_scale)))
        self.skip = skip
        if linear_update:
            # As latent_skip: no weights would tell a loader otherwise
            self.register_buffer("linear_update", torch.tensor(True))
        if skip:
            # The skip connections have no weights, so nothing else in the
            # state_dict would tell a loader they were there: this buffer does,
            # as delta_scale does for residual (widths_from_state_dict).
            self.register_buffer("latent_skip", torch.tensor(True))

        # Lift raw features to hidden_dim once
        self.node_encoder = nn.Linear(in_node_feat, hidden_dim)
        self.edge_encoder = nn.Linear(in_edge_feat, hidden_dim)
        # Kept apart from the encoders so their keys do not move, and so a
        # checkpoint holding "node_encoder_norm.weight" says it used layer_norm.
        self.node_encoder_norm = nn.LayerNorm(hidden_dim) if layer_norm else nn.Identity()
        self.edge_encoder_norm = nn.LayerNorm(hidden_dim) if layer_norm else nn.Identity()

        # Intermediate MP layers: hidden_dim → hidden_dim
        self.mp_layers = nn.ModuleList([
            FiniteVolumeGraphNet(
                n_f=hidden_dim,
                e_f=hidden_dim,
                msg_dim=msg_dim,
                out_dim=hidden_dim,
                hidden=mlp_hidden,
                aggr=aggr,
                msg_norm=layer_norm,
                node_norm=layer_norm,
                antisym=antisym == "all",
                linear_update=linear_update,
            )
            for _ in range(n_mp_layers - 1)
        ])

        # Final MP layer: hidden_dim → out_dim. Its node output is T, so no norm.
        self.mp_layers.append(
            FiniteVolumeGraphNet(
                n_f=hidden_dim,
                e_f=hidden_dim,
                msg_dim=msg_dim,
                out_dim=out_dim,
                hidden=mlp_hidden,
                aggr=aggr,
                msg_norm=layer_norm,
                antisym=antisym != "none",
                linear_update=linear_update,
            )
        )

    def forward(self, data):
        x         = self.node_encoder_norm(self.node_encoder(data.x))          # (N, hidden_dim)
        edge_attr = self.edge_encoder_norm(self.edge_encoder(data.edge_attr))  # (E, hidden_dim)

        # Reverse of every edge, once for all the layers that need it
        rev = None
        if any(layer.is_antisym for layer in self.mp_layers):
            rev = reverse_edge_index(data.edge_index, x.shape[0])

        last = len(self.mp_layers) - 1
        for k, layer in enumerate(self.mp_layers):
            out = layer(x, data.edge_index, edge_attr, rev)  # (N, hidden_dim) → ... → (N, out_dim)
            x = x + out if self.skip and k < last else out

        out = x.squeeze(-1)                             # (N,) for scalar T
        if self.residual:
            # data.x = [T window oldest -> newest | static node features], in
            # the same normalized units as the output
            out = data.x[:, self.history - 1] + self.delta_scale * out
        return out