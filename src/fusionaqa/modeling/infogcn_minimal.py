from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fusionaqa.modeling.graph import build_adjacency


def _activation(name: str = "relu") -> nn.Module:
    name = str(name).strip().lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leakyrelu":
        return nn.LeakyReLU(0.2, inplace=True)
    if name == "tanh":
        return nn.Tanh()
    if name in {"linear", "identity", ""}:
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name}")


def _bn_init(bn: nn.BatchNorm2d, scale: float) -> None:
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0.0)


def _conv_init(conv: nn.Conv2d) -> None:
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode="fan_out")
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0.0)


def _conv_branch_init(conv: nn.Conv2d, branches: int) -> None:
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, (2.0 / (n * k1 * k2 * branches)) ** 0.5)
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0.0)


class TemporalConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1),
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class MultiScaleTemporalConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilations: Tuple[int, ...] = (1, 2),
        residual: bool = True,
        residual_kernel_size: int = 1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        assert out_channels % (len(dilations) + 2) == 0, "out_channels must be multiple of branch count"

        num_branches = len(dilations) + 2
        branch_channels = out_channels // num_branches
        act = _activation(activation)

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0),
                    nn.BatchNorm2d(branch_channels),
                    act,
                    TemporalConv(
                        branch_channels,
                        branch_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        dilation=d,
                    ),
                )
                for d in dilations
            ]
        )
        self.branches.append(
            nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0),
                nn.BatchNorm2d(branch_channels),
                act,
                nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
                nn.BatchNorm2d(branch_channels),
            )
        )
        self.branches.append(
            nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0, stride=(stride, 1)),
                nn.BatchNorm2d(branch_channels),
            )
        )

        if not residual:
            self.residual = lambda t: 0.0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda t: t
        else:
            self.residual = TemporalConv(
                in_channels,
                out_channels,
                kernel_size=residual_kernel_size,
                stride=stride,
            )
        self.act = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([branch(x) for branch in self.branches], dim=1)
        out = out + self.residual(x)
        return self.act(out)


class SelfAttention(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, n_heads: int) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        self.scale = hidden_dim ** -0.5
        self.n_heads = int(n_heads)
        inner_dim = hidden_dim * self.n_heads
        self.to_qk = nn.Linear(in_channels, inner_dim * 2)
        self.ln = nn.LayerNorm(in_channels)
        nn.init.normal_(self.to_qk.weight, 0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, T, V]
        y = x.permute(0, 2, 3, 1).contiguous()  # [N, T, V, C]
        y = self.ln(y)
        qk = self.to_qk(y)
        q, k = torch.chunk(qk, 2, dim=-1)

        n, t, v, qdim = q.shape
        d = qdim // self.n_heads
        q = q.view(n, t, v, self.n_heads, d).permute(0, 1, 3, 2, 4).contiguous().view(n * t, self.n_heads, v, d)
        k = k.view(n, t, v, self.n_heads, d).permute(0, 1, 3, 2, 4).contiguous().view(n * t, self.n_heads, v, d)
        dots = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        return torch.softmax(dots, dim=-1).float()


class SAGraphConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, a_init: torch.Tensor) -> None:
        super().__init__()
        if a_init.ndim != 3:
            raise ValueError("a_init must be [H, V, V]")
        self.num_head = int(a_init.shape[0])
        self.shared_topology = nn.Parameter(a_init.clone().float(), requires_grad=True)
        self.conv_d = nn.ModuleList([nn.Conv2d(in_channels, out_channels, 1) for _ in range(self.num_head)])

        if in_channels != out_channels:
            self.down = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels))
        else:
            self.down = lambda x: x

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        rel_channels = max(8, in_channels // 8)
        self.attn = SelfAttention(in_channels, rel_channels, self.num_head)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                _conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                _bn_init(m, 1.0)
        _bn_init(self.bn, 1e-6)
        for conv in self.conv_d:
            _conv_branch_init(conv, self.num_head)

    def forward(self, x: torch.Tensor, attn: torch.Tensor = None) -> torch.Tensor:
        n, c, t, v = x.shape
        if attn is None:
            attn = self.attn(x)  # [N*T, H, V, V]
        a = attn * self.shared_topology.unsqueeze(0)  # [N*T, H, V, V]
        feature = x.permute(0, 2, 3, 1).contiguous().view(n * t, v, c)

        out = None
        for h in range(self.num_head):
            a_h = a[:, h, :, :]
            z = torch.bmm(a_h, feature)  # [N*T, V, C]
            z = z.view(n, t, v, c).permute(0, 3, 1, 2).contiguous()  # [N, C, T, V]
            z = self.conv_d[h](z)
            out = z if out is None else (out + z)

        out = self.bn(out)
        out = out + self.down(x)
        return self.relu(out)


class EncodingBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, a_init: torch.Tensor, stride: int = 1) -> None:
        super().__init__()
        self.agcn = SAGraphConv(in_channels, out_channels, a_init)
        self.tcn = MultiScaleTemporalConv(
            out_channels,
            out_channels,
            kernel_size=5,
            stride=stride,
            dilations=(1, 2),
            residual=False,
        )
        self.relu = nn.ReLU(inplace=True)
        if in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.tcn(self.agcn(x)) + self.residual(x))


class InfoGCNMinimal(nn.Module):
    """
    Minimal InfoGCN-style classifier adapted for AQA skeleton tensors.
    Input shape: [N, C, T, V, M], typically M=1.
    """

    def __init__(
        self,
        num_class: int,
        num_point: int = 22,
        num_person: int = 1,
        in_channels: int = 3,
        drop_out: float = 0.0,
        num_head: int = 3,
        noise_ratio: float = 0.1,
        k: int = 1,
    ) -> None:
        super().__init__()
        if num_class <= 1:
            raise ValueError(f"num_class must be > 1, got {num_class}")
        self.num_class = int(num_class)
        self.num_point = int(num_point)
        self.noise_ratio = float(noise_ratio)
        base_channel = 64
        self.feature_dim = int(base_channel * 4)

        self.data_bn = nn.BatchNorm1d(num_person * base_channel * self.num_point)
        self.register_buffer("a_vector", self._build_a_vector(self.num_point, k=int(k)))
        self.to_joint_embedding = nn.Linear(in_channels, base_channel)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_point, base_channel) * 0.02)

        a_init = torch.stack([torch.eye(self.num_point, dtype=torch.float32) for _ in range(int(num_head))], dim=0)
        self.l1 = EncodingBlock(base_channel, base_channel, a_init)
        self.l2 = EncodingBlock(base_channel, base_channel, a_init)
        self.l3 = EncodingBlock(base_channel, base_channel, a_init)
        self.l4 = EncodingBlock(base_channel, base_channel * 2, a_init, stride=2)
        self.l5 = EncodingBlock(base_channel * 2, base_channel * 2, a_init)
        self.l6 = EncodingBlock(base_channel * 2, base_channel * 2, a_init)
        self.l7 = EncodingBlock(base_channel * 2, base_channel * 4, a_init, stride=2)
        self.l8 = EncodingBlock(base_channel * 4, base_channel * 4, a_init)
        self.l9 = EncodingBlock(base_channel * 4, base_channel * 4, a_init)

        self.fc = nn.Linear(self.feature_dim, self.feature_dim)
        self.fc_mu = nn.Linear(self.feature_dim, self.feature_dim)
        self.fc_logvar = nn.Linear(self.feature_dim, self.feature_dim)
        self.decoder = nn.Linear(self.feature_dim, self.num_class)
        self.drop_out = nn.Dropout(float(drop_out)) if drop_out > 0 else nn.Identity()

        nn.init.xavier_uniform_(self.fc.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_uniform_(self.fc_mu.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_uniform_(self.fc_logvar.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.normal_(self.decoder.weight, 0, (2.0 / self.num_class) ** 0.5)

    @staticmethod
    def _build_a_vector(num_point: int, k: int) -> torch.Tensor:
        a = build_adjacency(num_point).clone().float()
        # Convert to binary, remove self loops for outward hops.
        a = (a > 0).float()
        a.fill_diagonal_(0.0)
        eye = torch.eye(num_point, dtype=torch.float32)
        if k <= 0:
            return eye
        return eye - torch.matrix_power(a, k)

    def _latent_sample(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training and self.noise_ratio > 0.0:
            std = torch.exp(self.noise_ratio * logvar.clamp(min=-10.0, max=10.0)).clamp(max=100.0)
            eps = torch.randn_like(std)
            return eps * std + mu
        return mu

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [N, C, T, V, M]
        if x.ndim != 5:
            raise ValueError(f"Expected x with shape [N, C, T, V, M], got {tuple(x.shape)}")
        n, c, t, v, m = x.shape
        if int(v) != self.num_point:
            raise ValueError(f"num_point mismatch, expected {self.num_point}, got {v}")

        x = x.permute(0, 4, 2, 3, 1).contiguous().view(n * m * t, v, c)  # [N*M*T, V, C]
        a = self.a_vector.to(x.device).unsqueeze(0).expand(n * m * t, -1, -1)
        x = torch.bmm(a, x)

        x = self.to_joint_embedding(x)
        x = x + self.pos_embedding[:, : self.num_point]
        d = x.shape[-1]
        x = x.view(n, m, t, v, d).permute(0, 1, 3, 4, 2).contiguous().view(n, m * v * d, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, d, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, d, t, v)

        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)

        c_new = x.shape[1]
        x = x.view(n, m, c_new, -1).mean(dim=3).mean(dim=1)
        x = F.relu(self.fc(x))
        x = self.drop_out(x)

        z_mu = self.fc_mu(x)
        z_logvar = self.fc_logvar(x)
        z = self._latent_sample(z_mu, z_logvar)
        return z, z_mu, z_logvar

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, z_mu, z_logvar = self.forward_features(x)
        logits = self.decoder(z)
        return logits, z_mu, z_logvar
