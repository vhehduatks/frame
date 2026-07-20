import math

import torch
import torch.nn as nn
from torch import Tensor


class SpatioTemporalTransformer(nn.Module):
    def __init__(
        self,
        num_keypoints: int,
        num_views: int,
        time_steps: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        residual_gate: bool = False,
        sensor_dim: int = 0,
        spatial_mode: str = "concat",
        tok_dim: int = 32,
        sensor_layout: str = "v1",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        # Ours (Task 8.7): optional per-joint residual gating (output =
        # input + sigmoid(gate) * delta; structural pass-through protection)
        # and optional per-timestep sensor features appended before embedding.
        self.residual_gate = residual_gate
        self.sensor_dim = sensor_dim
        # Ours (Task 17): how the per-step token is built.
        #   "concat"         (default) flatten joints + sensors -> Linear.
        #   "cross_attn"     16 joint tokens attend to 3 sensor tokens
        #                    (ctrlL xyz / ctrlR xyz / HMD height) per step,
        #                    then flatten -> step token. Needs sensor_dim=9.
        #   "concat_matched" concat + a residual MLP block sized to match
        #                    cross_attn's parameter count (capacity control).
        assert spatial_mode in ("concat", "cross_attn", "concat_matched")
        assert sensor_layout in ("v1", "v2"), sensor_layout
        self.spatial_mode = spatial_mode
        # Ours (Task 17.1): "v2" = three symmetric xyz sensors (ctrlL/ctrlR/
        # HMD) -> one shared 3->tok embed + a learned token-type embedding;
        # "v1" keeps the asymmetric per-sensor embeds (17a checkpoints).
        self.sensor_layout = sensor_layout
        self.num_keypoints = num_keypoints
        if residual_gate:
            self.gate = nn.Parameter(torch.full((num_keypoints, 1), -2.0))

        seq_len, in_dim = time_steps, num_views * num_keypoints * 3 + sensor_dim

        if spatial_mode == "cross_attn":
            assert sensor_dim == 9, "cross_attn tokenizes the 9-d sensors"
            self.joint_embed = nn.Linear(3, tok_dim)
            if sensor_layout == "v2":
                self.sens_embed = nn.Linear(3, tok_dim)
                self.sens_type = nn.Parameter(torch.zeros(3, tok_dim))
            else:
                self.sens_embed_ctl = nn.Linear(3, tok_dim)
                self.sens_embed_ctr = nn.Linear(3, tok_dim)
                self.sens_embed_hmd = nn.Linear(1, tok_dim)
            self.spatial_attn = nn.MultiheadAttention(
                tok_dim, num_heads=4, dropout=dropout, batch_first=True)
            self.spatial_norm = nn.LayerNorm(tok_dim)
            self.step_proj = nn.Linear(num_keypoints * tok_dim, embed_dim)
        else:
            # Linear embedding layer to project input features to the embedding dimension
            self.embedding = nn.Linear(in_dim, embed_dim)
            if spatial_mode == "concat_matched":
                # parameter match for cross_attn's extra modules:
                # (joint/sensor embeds + MHA + LN + step_proj) - embedding
                # = 267,392 - 29,696 = 237,696 for tok_dim=32, embed 512;
                # residual block params = 2*512*h + h + 512 -> h = 231.
                h = 231
                self.match_block = nn.Sequential(
                    nn.Linear(embed_dim, h), nn.GELU(), nn.Linear(h, embed_dim))

        # Positional encoding to retain temporal and joint position information
        self.positional_encoding = PositionalEncoding(max_len=seq_len, embed_dim=embed_dim)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output layer to project back to the original input dimension
        # (was in_dim // num_views; made explicit since in_dim may now
        # include sensor_dim which must not leak into the output size)
        self.output_layer = nn.Linear(embed_dim, num_keypoints * 3)

    def forward(self, joints_3D: Tensor, sensors: Tensor = None, *args, **kwargs) -> Tensor:
        """
        Args:
            joints_3D: Input tensor of shape (B, T, V, J, 3).
            sensors: Optional per-timestep sensor features (B, T, sensor_dim),
                already expressed in the same (floor) frame as joints_3D.

        Returns:
            Output tensor of shape (B, T, J, 3)
        """

        B, T, V, J, _ = joints_3D.shape

        if self.spatial_mode == "cross_attn":
            assert sensors is not None, "cross_attn needs sensors"
            self._out_shape = (B, T, J, 3)
            jt = joints_3D.mean(dim=2)                       # (B, T, J, 3)
            q = self.joint_embed(jt.reshape(B * T, J, 3))    # (B*T, J, tok)
            if self.sensor_layout == "v2":
                kv = (self.sens_embed(sensors.reshape(B * T, 3, 3))
                      + self.sens_type)                      # (B*T, 3, tok)
            else:
                kv = torch.stack([
                    self.sens_embed_ctl(sensors[..., 0:3]),
                    self.sens_embed_ctr(sensors[..., 3:6]),
                    self.sens_embed_hmd(sensors[..., 6:7]),
                ], dim=2).reshape(B * T, 3, -1)              # (B*T, 3, tok)
            att, _ = self.spatial_attn(q, kv, kv)
            tok = self.spatial_norm(q + att)                 # (B*T, J, tok)
            x = self.step_proj(tok.reshape(B, T, -1))        # (B, T, embed)
        else:
            joints_3D_fl_flat = self.flatten(joints_3D)
            if self.sensor_dim:
                assert sensors is not None, "model built with sensor_dim but no sensors given"
                joints_3D_fl_flat = torch.cat([joints_3D_fl_flat, sensors], dim=-1)

            # Apply embedding layer
            x = self.embedding(joints_3D_fl_flat)  # Shape: (B, T, embed_dim)
            if self.spatial_mode == "concat_matched":
                x = x + self.match_block(x)

        x = self.positional_encoding(x) + x  # Add positional encoding

        # Pass through transformer encoder
        x = self.transformer_encoder(x)  # Shape: (B, T, embed_dim)

        # Project back to original input dimension for all time steps
        x = self.output_layer(x)  # Shape: (B, T, C)

        out = self.unflatten(x)
        if self.residual_gate:
            # per-joint gated residual on top of the (view-averaged) input
            out = joints_3D.mean(dim=2) + torch.sigmoid(self.gate) * out
        return out

    def flatten(self, joints_3D: Tensor):
        B, T, V, J, _ = joints_3D.shape
        self._out_shape = (B, T, J, 3)
        return joints_3D.view(B, T, V * J * 3)

    def unflatten(self, joints_3D: Tensor):
        return joints_3D.view(self._out_shape)


class PositionalEncoding(nn.Module):
    def __init__(self, max_len: int, embed_dim: int, scale: float = 10000.0, inverted: bool = True):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1) if not inverted else torch.arange(max_len - 1, -1, -1).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * -(math.log(scale) / embed_dim))

        pos_enc = torch.zeros(max_len, embed_dim)
        pos_enc[:, 0::2] = torch.sin(position * div_term)
        pos_enc[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pos_enc", pos_enc.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(1)
        return self.pos_enc[:, -length:]
