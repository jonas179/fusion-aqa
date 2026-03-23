import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import load_manifest_splits
from fusionaqa.data.manifest import AQASample
from fusionaqa.data.skeleton_io import load_skeleton, normalize_skeleton, temporal_resample
from fusionaqa.modeling.backbone import GraphTemporalEncoder
from fusionaqa.modeling.graph import build_adjacency
from fusionaqa.modeling.infogcn_minimal import InfoGCNMinimal
from fusionaqa.utils.metrics import multiclass_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_valid_mask(mask: Dict[str, float], key: str, fallback: str, default: float = 0.0) -> bool:
    if not isinstance(mask, dict):
        return bool(default > 0.5)
    if key in mask:
        return float(mask.get(key, default)) > 0.5
    if fallback in mask:
        return float(mask.get(fallback, default)) > 0.5
    return bool(default > 0.5)


def _extract_label(sample: AQASample, label_mode: str) -> Optional[int]:
    mode = str(label_mode).strip().lower()
    dataset_id = str(sample.dataset_id)
    targets = sample.targets if isinstance(sample.targets, dict) else {}
    mask = sample.target_mask if isinstance(sample.target_mask, dict) else {}
    meta = sample.meta if isinstance(sample.meta, dict) else {}

    if mode == "uiprmd_binary":
        if dataset_id != "uiprmd":
            return None
        if _is_valid_mask(mask, "violations", "violation", default=0.0):
            v = targets.get("violations", sample.violations or [])
            if isinstance(v, (list, tuple)):
                return int(any(float(x) > 0.5 for x in v))
        if "is_incorrect" in meta:
            return int(bool(meta.get("is_incorrect")))
        return None

    if mode == "kimore_group_binary":
        if dataset_id != "kimore":
            return None
        cohort = str(meta.get("cohort", "")).strip().upper()
        if not cohort:
            return None
        return 1 if cohort == "CG" else 0

    raise ValueError(f"Unsupported label_mode={label_mode}. Expected binary label mode.")


def _filter_records(
    samples: Sequence[AQASample],
    dataset_filter: str,
    label_mode: str,
    action_id: int = -1,
) -> List[Tuple[AQASample, int]]:
    out: List[Tuple[AQASample, int]] = []
    d_filter = str(dataset_filter).strip().lower()
    for s in samples:
        ds = str(s.dataset_id).strip().lower()
        if d_filter not in {"", "all"} and ds != d_filter:
            continue
        if int(action_id) >= 0 and int(s.action) != int(action_id):
            continue
        label = _extract_label(s, label_mode=label_mode)
        if label is None:
            continue
        out.append((s, int(label)))
    return out


class ManifestClassificationDataset(Dataset):
    def __init__(
        self,
        records: Sequence[Tuple[AQASample, int]],
        sequence_length: int,
        num_joints: int,
        use_uiprmd_angles: bool = False,
        disable_normalize: bool = False,
    ) -> None:
        self.records = list(records)
        self.sequence_length = int(sequence_length)
        self.num_joints = int(num_joints)
        self.use_uiprmd_angles = bool(use_uiprmd_angles)
        self.disable_normalize = bool(disable_normalize)
        self.in_channels = 6 if self.use_uiprmd_angles else 3

    @staticmethod
    def _uiprmd_angle_path(pos_path: str) -> str:
        p = str(pos_path)
        q = p.replace("/Positions/", "/Angles/")
        q = q.replace("_positions_inc.txt", "_angles_inc.txt").replace("_positions.txt", "_angles.txt")
        return q

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample, label = self.records[idx]
        seq = load_skeleton(sample.path)
        if not self.disable_normalize:
            seq = normalize_skeleton(seq)
        seq = temporal_resample(seq, self.sequence_length)

        t, j, c = seq.shape
        if j > self.num_joints:
            seq = seq[:, : self.num_joints, :]
        elif j < self.num_joints:
            pad = np.zeros((t, self.num_joints - j, c), dtype=np.float32)
            seq = np.concatenate([seq, pad], axis=1)

        if self.use_uiprmd_angles and str(sample.dataset_id).strip().lower() == "uiprmd":
            ang_path = self._uiprmd_angle_path(sample.path)
            ang_seq = load_skeleton(ang_path)
            ang_seq = temporal_resample(ang_seq, self.sequence_length)
            ta, ja, ca = ang_seq.shape
            if ja > self.num_joints:
                ang_seq = ang_seq[:, : self.num_joints, :]
            elif ja < self.num_joints:
                pad = np.zeros((ta, self.num_joints - ja, ca), dtype=np.float32)
                ang_seq = np.concatenate([ang_seq, pad], axis=1)
            seq = np.concatenate([seq, ang_seq], axis=-1)

        x = torch.from_numpy(seq).float().permute(2, 0, 1).unsqueeze(-1)  # [C,T,V,1]
        return {
            "x": x,
            "y": torch.tensor(int(label), dtype=torch.long),
            "action": torch.tensor(int(sample.action), dtype=torch.long),
            "dataset_id": str(sample.dataset_id),
        }


class InfoGCNClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        joints: int,
        in_channels: int,
        dropout: float,
        num_heads: int,
        noise_ratio: float,
        k_hop: int,
        cls_head_type: str = "native",
        cls_hidden_dim: int = 256,
        cls_action_emb_dim: int = 0,
        cls_use_kinematic_aux: bool = False,
        num_actions: int = 10,
    ) -> None:
        super().__init__()
        self.net = InfoGCNMinimal(
            num_class=int(num_classes),
            num_point=int(joints),
            num_person=1,
            in_channels=int(in_channels),
            drop_out=float(dropout),
            num_head=int(num_heads),
            noise_ratio=float(noise_ratio),
            k=int(k_hop),
        )
        self.cls_head_type = str(cls_head_type).strip().lower()
        self.cls_action_emb_dim = int(max(0, int(cls_action_emb_dim)))
        self.cls_use_kinematic_aux = bool(cls_use_kinematic_aux)
        self.action_embed: Optional[nn.Embedding] = None
        if self.cls_action_emb_dim > 0:
            self.action_embed = nn.Embedding(int(num_actions), self.cls_action_emb_dim)

        in_dim = int(self.net.feature_dim)
        if self.action_embed is not None:
            in_dim += int(self.cls_action_emb_dim)
        if self.cls_use_kinematic_aux:
            in_dim += 8

        if self.cls_head_type == "native" and in_dim == int(self.net.feature_dim):
            self.classifier = None
        elif self.cls_head_type in {"linear", "native"}:
            self.classifier = nn.Linear(in_dim, int(num_classes))
        elif self.cls_head_type == "mlp":
            h = int(max(8, int(cls_hidden_dim)))
            self.classifier = nn.Sequential(
                nn.Linear(in_dim, h),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(h, int(num_classes)),
            )
        else:
            raise ValueError(f"Unsupported cls_head_type={cls_head_type}")

    @staticmethod
    def _kinematic_stats_from_x(x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, T, V, 1]
        seq = x.squeeze(-1).permute(0, 2, 3, 1).contiguous()  # [N, T, V, C]
        vel = seq[:, 1:] - seq[:, :-1]
        if vel.shape[1] > 1:
            acc = vel[:, 1:] - vel[:, :-1]
        else:
            acc = torch.zeros_like(vel[:, :1])
        if acc.shape[1] > 1:
            jerk = torch.abs(acc[:, 1:] - acc[:, :-1]).mean(dim=(1, 2, 3))
        else:
            jerk = torch.zeros(seq.shape[0], device=seq.device, dtype=seq.dtype)

        speed = torch.linalg.norm(vel, dim=-1) if vel.numel() > 0 else torch.zeros(seq.shape[0], 1, 1, device=seq.device)
        accel = torch.linalg.norm(acc, dim=-1) if acc.numel() > 0 else torch.zeros(seq.shape[0], 1, 1, device=seq.device)
        x_range = seq[..., 0].amax(dim=(1, 2)) - seq[..., 0].amin(dim=(1, 2))
        y_range = seq[..., 1].amax(dim=(1, 2)) - seq[..., 1].amin(dim=(1, 2))
        z_range = seq[..., 2].amax(dim=(1, 2)) - seq[..., 2].amin(dim=(1, 2))
        stats = torch.stack(
            [
                speed.mean(dim=(1, 2)),
                speed.std(dim=(1, 2)),
                accel.mean(dim=(1, 2)),
                accel.std(dim=(1, 2)),
                y_range,
                x_range,
                z_range,
                jerk,
            ],
            dim=1,
        )
        return stats

    def forward(self, x: torch.Tensor, action_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.classifier is None:
            logits, _, _ = self.net(x)
            return logits

        z, _, _ = self.net.forward_features(x)
        parts = [z]
        if self.action_embed is not None:
            if action_ids is None:
                raise ValueError("action_ids is required when cls_action_emb_dim > 0")
            parts.append(self.action_embed(action_ids))
        if self.cls_use_kinematic_aux:
            parts.append(self._kinematic_stats_from_x(x))
        h = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        return self.classifier(h)


class GraphTemporalClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        joints: int,
        in_channels: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        use_vib: bool = False,
    ) -> None:
        super().__init__()
        adjacency = build_adjacency(int(joints))
        self.encoder = GraphTemporalEncoder(
            input_dim=int(in_channels),
            hidden_dim=int(hidden_dim),
            num_layers=int(num_layers),
            adjacency=adjacency,
            dropout=float(dropout),
            use_variational_bottleneck=bool(use_vib),
        )
        self.cls = nn.Linear(int(hidden_dim), int(num_classes))

    def forward(self, x: torch.Tensor, action_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        seq = x.squeeze(-1).permute(0, 2, 3, 1).contiguous()  # [N,T,V,C]
        _, pooled_or_z, _, _ = self.encoder(seq)
        return self.cls(pooled_or_z)


def _rankdata(a: np.ndarray) -> np.ndarray:
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    arr = a[sorter]
    obs = np.r_[True, arr[1:] != arr[:-1]]
    starts = np.nonzero(obs)[0]
    ends = np.r_[starts[1:], len(a)]
    ranks = np.zeros(len(a), dtype=np.float64)
    for s, e in zip(starts, ends):
        ranks[s:e] = (s + e - 1) / 2.0 + 1.0
    return ranks[inv]


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(min(x_arr.size, y_arr.size))
    if n < 2:
        return 0.0
    x_arr = x_arr[:n]
    y_arr = y_arr[:n]
    rx = _rankdata(x_arr)
    ry = _rankdata(y_arr)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    cov = float(np.mean((rx - rx.mean()) * (ry - ry.mean())))
    return float(cov / (sx * sy))


def _safe_int(v: object, default: int) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _safe_float(v: object, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate binary-spearman for a finished classifier run directory.")
    parser.add_argument("--run_dir", required=True, type=str)
    parser.add_argument("--checkpoint", default="best.pt", type=str, choices=["best.pt", "last.pt"])
    parser.add_argument("--split", default="test", type=str, choices=["train", "val", "test"])
    parser.add_argument("--output_name", default="binary_spearman_eval.json", type=str)
    parser.add_argument("--device", default="", type=str, help="Override device from config_used.json if set.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    cfg_path = run_dir / "config_used.json"
    ckpt_path = run_dir / str(args.checkpoint)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config: {cfg_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seed_everything(_safe_int(cfg.get("seed", 42), 42))

    manifest = str(cfg["manifest"])
    if not Path(manifest).is_absolute():
        manifest = str((ROOT / manifest).resolve())
    dataset = str(cfg.get("dataset", "uiprmd"))
    label_mode = str(cfg.get("label_mode", "uiprmd_binary"))
    action_id = _safe_int(cfg.get("action_id", -1), -1)
    sequence_length = _safe_int(cfg.get("sequence_length", 120), 120)
    joints = _safe_int(cfg.get("joints", 22), 22)
    batch_size = _safe_int(cfg.get("batch_size", 16), 16)
    num_workers = _safe_int(cfg.get("num_workers", 0), 0)
    backbone = str(cfg.get("backbone", "infogcn")).strip().lower()
    num_heads = _safe_int(cfg.get("num_heads", 3), 3)
    noise_ratio = _safe_float(cfg.get("noise_ratio", 0.0), 0.0)
    k_hop = _safe_int(cfg.get("k_hop", 1), 1)
    hidden_dim = _safe_int(cfg.get("hidden_dim", 128), 128)
    num_layers = _safe_int(cfg.get("num_layers", 4), 4)
    dropout = _safe_float(cfg.get("dropout", 0.1), 0.1)
    graph_use_vib = bool(cfg.get("graph_use_vib", False))
    use_uiprmd_angles = bool(cfg.get("use_uiprmd_angles", False))
    disable_normalize = bool(cfg.get("disable_normalize", False))
    cls_head_type = str(cfg.get("cls_head_type", "native"))
    cls_hidden_dim = _safe_int(cfg.get("cls_hidden_dim", 256), 256)
    cls_action_emb_dim = _safe_int(cfg.get("cls_action_emb_dim", 0), 0)
    cls_use_kinematic_aux = bool(cfg.get("cls_use_kinematic_aux", False))
    num_actions = _safe_int(cfg.get("num_actions", 10), 10)

    device_name = str(args.device).strip().lower() if str(args.device).strip() else str(cfg.get("device", "cuda")).strip().lower()
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    train_samples, val_samples, test_samples = load_manifest_splits(manifest)
    if args.split == "train":
        source_samples = train_samples
    elif args.split == "val":
        source_samples = val_samples
    else:
        source_samples = test_samples

    records = _filter_records(
        source_samples,
        dataset_filter=dataset,
        label_mode=label_mode,
        action_id=action_id,
    )
    if not records:
        raise RuntimeError("No records found after filtering.")

    max_label = max(int(y) for _, y in records)
    num_classes = max_label + 1
    if num_classes != 2:
        raise RuntimeError(f"Expected binary classes=2, got {num_classes}.")

    dset = ManifestClassificationDataset(
        records=records,
        sequence_length=sequence_length,
        num_joints=joints,
        use_uiprmd_angles=use_uiprmd_angles,
        disable_normalize=disable_normalize,
    )
    loader = DataLoader(dset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    in_channels = int(dset.in_channels)

    if backbone == "graph_temporal":
        model = GraphTemporalClassifier(
            num_classes=2,
            joints=joints,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            use_vib=graph_use_vib,
        )
    else:
        model = InfoGCNClassifier(
            num_classes=2,
            joints=joints,
            in_channels=in_channels,
            dropout=dropout,
            num_heads=num_heads,
            noise_ratio=noise_ratio,
            k_hop=k_hop,
            cls_head_type=cls_head_type,
            cls_hidden_dim=cls_hidden_dim,
            cls_action_emb_dim=cls_action_emb_dim,
            cls_use_kinematic_aux=cls_use_kinematic_aux,
            num_actions=num_actions,
        )
    ckpt_obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        state_dict = ckpt_obj["model"]
    else:
        state_dict = ckpt_obj
    model.load_state_dict(state_dict)
    model.to(device).eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    p_pos: List[float] = []
    by_ds: Dict[str, Dict[str, List[float]]] = {}

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            action_ids = batch.get("action", None)
            if action_ids is not None:
                action_ids = action_ids.to(device)
            y = batch["y"].cpu().numpy().astype(np.int64).tolist()
            ds = [str(v) for v in batch.get("dataset_id", ["unknown"] * len(y))]
            logits = model(x, action_ids=action_ids)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred = np.argmax(probs, axis=1).astype(np.int64).tolist()
            pos = probs[:, 1].astype(np.float64).tolist()

            y_true.extend(y)
            y_pred.extend(pred)
            p_pos.extend(pos)

            for i in range(len(y)):
                dsi = ds[i] if i < len(ds) else "unknown"
                sub = by_ds.setdefault(dsi, {"y_true": [], "y_pred": [], "p_pos": []})
                sub["y_true"].append(int(y[i]))
                sub["y_pred"].append(int(pred[i]))
                sub["p_pos"].append(float(pos[i]))

    cls_m = multiclass_metrics(np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64))
    sp = _spearman(p_pos, y_true)

    by_ds_out: Dict[str, Dict[str, float]] = {}
    for k, sub in sorted(by_ds.items()):
        m = multiclass_metrics(np.asarray(sub["y_true"], dtype=np.int64), np.asarray(sub["y_pred"], dtype=np.int64))
        by_ds_out[k] = {
            "accuracy": float(m["accuracy"]),
            "macro_f1": float(m["macro_f1"]),
            "spearman_prob_label": float(_spearman(sub["p_pos"], sub["y_true"])),
            "num_samples": int(len(sub["y_true"])),
        }

    out = {
        "run_dir": str(run_dir),
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "manifest": str(manifest),
        "dataset": dataset,
        "label_mode": label_mode,
        "backbone": backbone,
        "in_channels": int(in_channels),
        "use_uiprmd_angles": bool(use_uiprmd_angles),
        "disable_normalize": bool(disable_normalize),
        "cls_head_type": cls_head_type,
        "cls_hidden_dim": int(cls_hidden_dim),
        "cls_action_emb_dim": int(cls_action_emb_dim),
        "cls_use_kinematic_aux": bool(cls_use_kinematic_aux),
        "num_actions": int(num_actions),
        "action_id": int(action_id),
        "device_used": str(device),
        "accuracy": float(cls_m["accuracy"]),
        "macro_f1": float(cls_m["macro_f1"]),
        "spearman_prob_label": float(sp),
        "num_samples": int(len(y_true)),
        "by_dataset": by_ds_out,
    }
    out_path = run_dir / str(args.output_name)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
