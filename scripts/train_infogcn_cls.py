import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

    if mode == "quality_bin":
        if not _is_valid_mask(mask, "quality_bin", "coarse", default=0.0):
            return None
        if "quality_bin" in targets:
            try:
                return int(targets["quality_bin"])
            except (TypeError, ValueError):
                return None
        return int(sample.quality_bin)

    if mode == "action":
        return int(sample.action)

    raise ValueError(f"Unsupported label_mode={label_mode}")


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
        # x: [N, C, T, V, 1] -> [N, T, V, C]
        seq = x.squeeze(-1).permute(0, 2, 3, 1).contiguous()
        _, pooled_or_z, _, _ = self.encoder(seq)
        return self.cls(pooled_or_z)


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

        x = torch.from_numpy(seq).float().permute(2, 0, 1).unsqueeze(-1)  # [C, T, V, M=1]
        return {
            "x": x,
            "y": torch.tensor(int(label), dtype=torch.long),
            "action": torch.tensor(int(sample.action), dtype=torch.long),
            "dataset_id": str(sample.dataset_id),
        }


def _multiclass_result(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    if not y_true or not y_pred:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    return multiclass_metrics(yt, yp)


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    grad_clip: float = 0.0,
) -> Dict[str, object]:
    train = optimizer is not None
    model.train(train)

    n_samples = 0
    total_loss = 0.0
    y_true: List[int] = []
    y_pred: List[int] = []
    y_true_ds: Dict[str, List[int]] = defaultdict(list)
    y_pred_ds: Dict[str, List[int]] = defaultdict(list)

    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        action_ids = batch.get("action", None)
        if action_ids is not None:
            action_ids = action_ids.to(device)
        ds = batch.get("dataset_id", ["unknown"] * int(y.shape[0]))
        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(x, action_ids=action_ids)
            loss = F.cross_entropy(logits, y)
            if train:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        batch_size = int(y.shape[0])
        n_samples += batch_size
        total_loss += float(loss.item()) * batch_size
        pred = logits.argmax(dim=-1)
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())
        for i in range(batch_size):
            dsi = str(ds[i]) if isinstance(ds, (list, tuple)) else "unknown"
            y_true_ds[dsi].append(int(y[i].item()))
            y_pred_ds[dsi].append(int(pred[i].item()))

    out = _multiclass_result(y_true, y_pred)
    out["loss"] = float(total_loss / max(1, n_samples))
    out["num_samples"] = int(n_samples)

    by_dataset = {}
    for ds_key in sorted(set(list(y_true_ds.keys()) + list(y_pred_ds.keys()))):
        m = _multiclass_result(y_true_ds.get(ds_key, []), y_pred_ds.get(ds_key, []))
        m["num_samples"] = int(min(len(y_true_ds.get(ds_key, [])), len(y_pred_ds.get(ds_key, []))))
        by_dataset[ds_key] = m
    out["by_dataset"] = by_dataset
    return out


def _label_hist(records: Sequence[Tuple[AQASample, int]]) -> Dict[int, int]:
    hist: Dict[int, int] = defaultdict(int)
    for _, y in records:
        hist[int(y)] += 1
    return dict(sorted(hist.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skeleton classifier (InfoGCN/GraphTemporal) on manifest-based data.")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--dataset", default="uiprmd", type=str, help="all|uiprmd|kimore")
    parser.add_argument(
        "--label_mode",
        default="uiprmd_binary",
        type=str,
        choices=["uiprmd_binary", "kimore_group_binary", "quality_bin", "action"],
    )
    parser.add_argument("--sequence_length", default=120, type=int)
    parser.add_argument("--joints", default=22, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--lr", default=3e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--backbone", default="infogcn", choices=["infogcn", "graph_temporal"], type=str)
    parser.add_argument("--action_id", default=-1, type=int, help="If >=0, keep only this action id.")
    parser.add_argument("--dropout", default=0.0, type=float)
    parser.add_argument("--num_heads", default=3, type=int)
    parser.add_argument("--noise_ratio", default=0.1, type=float)
    parser.add_argument("--k_hop", default=1, type=int)
    parser.add_argument("--hidden_dim", default=128, type=int)
    parser.add_argument("--num_layers", default=4, type=int)
    parser.add_argument("--graph_use_vib", action="store_true")
    parser.add_argument("--use_uiprmd_angles", action="store_true", help="Concatenate UI-PRMD Angles (xyz+ang => 6ch).")
    parser.add_argument("--disable_normalize", action="store_true", help="Disable root-center/scale normalization for xyz.")
    parser.add_argument("--cls_head_type", default="native", type=str, choices=["native", "linear", "mlp"])
    parser.add_argument("--cls_hidden_dim", default=256, type=int)
    parser.add_argument("--cls_action_emb_dim", default=0, type=int)
    parser.add_argument("--cls_use_kinematic_aux", action="store_true")
    parser.add_argument("--num_actions", default=10, type=int)
    parser.add_argument("--scheduler", default="none", type=str, choices=["none", "plateau", "cosine"])
    parser.add_argument("--lr_patience", default=2, type=int, help="Patience for plateau scheduler.")
    parser.add_argument("--lr_factor", default=0.5, type=float, help="Decay factor for plateau scheduler.")
    parser.add_argument("--min_lr", default=1e-6, type=float)
    parser.add_argument("--early_stop_patience", default=-1, type=int, help="<=0 disables early stopping.")
    parser.add_argument("--early_stop_min_delta", default=0.0, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="cuda", type=str)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(int(args.seed))
    device_name = str(args.device).strip().lower()
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    train_samples, val_samples, test_samples = load_manifest_splits(args.manifest)
    train_records = _filter_records(
        train_samples,
        dataset_filter=args.dataset,
        label_mode=args.label_mode,
        action_id=int(args.action_id),
    )
    val_records = _filter_records(
        val_samples,
        dataset_filter=args.dataset,
        label_mode=args.label_mode,
        action_id=int(args.action_id),
    )
    test_records = _filter_records(
        test_samples,
        dataset_filter=args.dataset,
        label_mode=args.label_mode,
        action_id=int(args.action_id),
    )

    if len(train_records) == 0:
        raise RuntimeError("No train samples left after dataset/label filtering.")
    if len(val_records) == 0:
        raise RuntimeError("No val samples left after dataset/label filtering.")
    if len(test_records) == 0:
        raise RuntimeError("No test samples left after dataset/label filtering.")

    max_label = max([y for _, y in train_records + val_records + test_records])
    num_classes = int(max_label + 1)
    if num_classes <= 1:
        raise RuntimeError(f"Invalid num_classes={num_classes}; please check label_mode={args.label_mode}.")

    print(f"Train/Val/Test: {len(train_records)}/{len(val_records)}/{len(test_records)}")
    print(f"Label hist train: {json.dumps(_label_hist(train_records), ensure_ascii=False)}")
    print(f"Label hist val: {json.dumps(_label_hist(val_records), ensure_ascii=False)}")
    print(f"Label hist test: {json.dumps(_label_hist(test_records), ensure_ascii=False)}")

    train_set = ManifestClassificationDataset(
        records=train_records,
        sequence_length=args.sequence_length,
        num_joints=args.joints,
        use_uiprmd_angles=bool(args.use_uiprmd_angles),
        disable_normalize=bool(args.disable_normalize),
    )
    val_set = ManifestClassificationDataset(
        records=val_records,
        sequence_length=args.sequence_length,
        num_joints=args.joints,
        use_uiprmd_angles=bool(args.use_uiprmd_angles),
        disable_normalize=bool(args.disable_normalize),
    )
    test_set = ManifestClassificationDataset(
        records=test_records,
        sequence_length=args.sequence_length,
        num_joints=args.joints,
        use_uiprmd_angles=bool(args.use_uiprmd_angles),
        disable_normalize=bool(args.disable_normalize),
    )
    in_channels = int(train_set.in_channels)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    if str(args.backbone).strip().lower() == "graph_temporal":
        model = GraphTemporalClassifier(
            num_classes=num_classes,
            joints=args.joints,
            in_channels=in_channels,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            use_vib=bool(args.graph_use_vib),
        ).to(device)
    else:
        model = InfoGCNClassifier(
            num_classes=num_classes,
            joints=args.joints,
            in_channels=in_channels,
            dropout=args.dropout,
            num_heads=args.num_heads,
            noise_ratio=args.noise_ratio,
            k_hop=args.k_hop,
            cls_head_type=str(args.cls_head_type),
            cls_hidden_dim=int(args.cls_hidden_dim),
            cls_action_emb_dim=int(args.cls_action_emb_dim),
            cls_use_kinematic_aux=bool(args.cls_use_kinematic_aux),
            num_actions=int(args.num_actions),
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler_name = str(args.scheduler).strip().lower()
    scheduler = None
    if scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(args.lr_factor),
            patience=max(0, int(args.lr_patience)),
            min_lr=float(args.min_lr),
        )
    elif scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(args.epochs)),
            eta_min=float(args.min_lr),
        )

    best_acc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    metrics_path = output_dir / "metrics_epoch.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    executed_epochs = 0
    min_delta = float(args.early_stop_min_delta)
    early_patience = int(args.early_stop_patience)
    for epoch in range(1, int(args.epochs) + 1):
        executed_epochs = int(epoch)
        train_metric = _run_epoch(model, train_loader, device, optimizer=optimizer, grad_clip=float(args.grad_clip))
        val_metric = _run_epoch(model, val_loader, device, optimizer=None)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_metric['loss']:.4f} train_acc={train_metric['accuracy']:.4f} "
            f"val_loss={val_metric['loss']:.4f} val_acc={val_metric['accuracy']:.4f} "
            f"val_f1={val_metric['macro_f1']:.4f} lr={cur_lr:.6e}"
        )

        record = {"epoch": epoch, "train": train_metric, "val": val_metric, "lr": cur_lr}
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_metric": train_metric,
            "val_metric": val_metric,
            "lr": cur_lr,
            "args": vars(args),
        }
        torch.save(ckpt, last_path)
        cur_val_acc = float(val_metric["accuracy"])
        improved = cur_val_acc > (best_acc + min_delta)
        if improved:
            best_acc = cur_val_acc
            best_epoch = int(epoch)
            epochs_no_improve = 0
            torch.save(ckpt, best_path)
        else:
            epochs_no_improve += 1

        if scheduler_name == "plateau" and scheduler is not None:
            scheduler.step(cur_val_acc)
        elif scheduler_name == "cosine" and scheduler is not None:
            scheduler.step()

        if early_patience > 0 and epochs_no_improve >= early_patience:
            print(
                f"[EarlyStop] epoch={epoch} no_improve={epochs_no_improve} "
                f"best_epoch={best_epoch} best_val_acc={best_acc:.4f}"
            )
            break

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])

    test_metric = _run_epoch(model, test_loader, device, optimizer=None)
    print(
        f"[Test] loss={test_metric['loss']:.4f} "
        f"acc={test_metric['accuracy']:.4f} macro_f1={test_metric['macro_f1']:.4f}"
    )

    summary = {
        "manifest": str(Path(args.manifest).resolve()),
        "output_dir": str(output_dir),
        "backbone": str(args.backbone),
        "dataset": args.dataset,
        "label_mode": args.label_mode,
        "action_id": int(args.action_id),
        "epochs_planned": int(args.epochs),
        "epochs_executed": int(executed_epochs),
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_acc),
        "num_classes": num_classes,
        "in_channels": int(in_channels),
        "seed": int(args.seed),
        "device_used": str(device),
        "train_size": len(train_records),
        "val_size": len(val_records),
        "test_size": len(test_records),
        "test_metric": test_metric,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with (output_dir / "config_used.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
