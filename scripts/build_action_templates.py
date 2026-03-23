import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import load_manifest_splits
from fusionaqa.data.skeleton_io import load_skeleton, normalize_skeleton, temporal_resample


def _safe_score(sample) -> Tuple[bool, float]:
    score_mask = float(sample.target_mask.get("score", sample.target_mask.get("fine", 1.0)))
    if score_mask <= 0.5:
        return False, 0.0
    if isinstance(sample.targets, dict) and "score" in sample.targets:
        try:
            return True, float(sample.targets["score"])
        except Exception:
            pass
    return True, float(sample.score)


def _is_correct_sample(sample, score_threshold: float) -> bool:
    meta = sample.meta if isinstance(sample.meta, dict) else {}
    if "is_incorrect" in meta:
        try:
            return not bool(meta.get("is_incorrect"))
        except Exception:
            pass

    v_mask = float(sample.target_mask.get("violations", sample.target_mask.get("violation", 0.0)))
    if v_mask > 0.5 and isinstance(sample.targets, dict):
        violations = sample.targets.get("violations", sample.violations)
        if isinstance(violations, (list, tuple)) and len(violations) > 0:
            return bool(np.sum(np.asarray(violations, dtype=np.float32) > 0.5) == 0)

    has_score, score = _safe_score(sample)
    if has_score:
        return bool(score >= score_threshold)
    return True


def _is_incorrect_sample(sample, score_threshold_low: float) -> bool:
    meta = sample.meta if isinstance(sample.meta, dict) else {}
    if "is_incorrect" in meta:
        try:
            return bool(meta.get("is_incorrect"))
        except Exception:
            pass

    v_mask = float(sample.target_mask.get("violations", sample.target_mask.get("violation", 0.0)))
    if v_mask > 0.5 and isinstance(sample.targets, dict):
        violations = sample.targets.get("violations", sample.violations)
        if isinstance(violations, (list, tuple)) and len(violations) > 0:
            if bool(np.sum(np.asarray(violations, dtype=np.float32) > 0.5) > 0):
                return True

    has_score, score = _safe_score(sample)
    if has_score:
        return bool(score <= score_threshold_low)
    return False


def _load_resampled(path: str, target_t: int) -> np.ndarray:
    seq = load_skeleton(path)
    seq = normalize_skeleton(seq)
    seq = temporal_resample(seq, target_t)
    return seq.astype(np.float32)


def _select_diverse_indices(flat: np.ndarray, scores: np.ndarray, k: int) -> List[int]:
    n = int(flat.shape[0])
    k = int(max(1, min(k, n)))
    if n <= k:
        return list(range(n))
    order = np.argsort(-scores)
    first = int(order[0]) if order.size > 0 else 0
    selected = [first]
    dist = np.linalg.norm(flat - flat[first : first + 1], axis=1)
    dist[first] = -1.0
    while len(selected) < k:
        idx = int(np.argmax(dist))
        if idx in selected:
            break
        selected.append(idx)
        cur = np.linalg.norm(flat - flat[idx : idx + 1], axis=1)
        dist = np.minimum(dist, cur)
        dist[selected] = -1.0
    return selected


def _dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """
    Compute DTW distance between two skeleton sequences.
    seq: [T, J, C]
    """
    a = seq_a.reshape(seq_a.shape[0], -1).astype(np.float32)
    b = seq_b.reshape(seq_b.shape[0], -1).astype(np.float32)
    # Frame-wise local cost matrix: mean absolute difference.
    cost = np.abs(a[:, None, :] - b[None, :, :]).mean(axis=2)  # [Ta, Tb]
    ta, tb = cost.shape
    inf = np.float32(1e30)
    dp = np.full((ta + 1, tb + 1), inf, dtype=np.float32)
    dp[0, 0] = 0.0
    for i in range(1, ta + 1):
        row = dp[i]
        prev = dp[i - 1]
        c = cost[i - 1]
        for j in range(1, tb + 1):
            row[j] = c[j - 1] + min(prev[j], row[j - 1], prev[j - 1])
    # Normalize by path-length proxy to keep scale stable across T.
    return float(dp[ta, tb] / max(1, ta + tb))


def _pairwise_distance_matrix(arr: np.ndarray, mode: str) -> np.ndarray:
    """
    arr: [N, T, J, C]
    return: [N, N]
    """
    n = int(arr.shape[0])
    dmat = np.zeros((n, n), dtype=np.float32)
    mode = str(mode).strip().lower()
    if mode not in {"euclidean", "dtw"}:
        raise ValueError(f"Unsupported distance_mode={mode}, expected euclidean|dtw")
    if mode == "euclidean":
        flat = arr.reshape(n, -1).astype(np.float32)
        for i in range(n):
            diff = flat[i : i + 1] - flat
            dist = np.linalg.norm(diff, axis=1)
            dmat[i] = dist.astype(np.float32)
        return dmat
    for i in range(n):
        for j in range(i + 1, n):
            dist = _dtw_distance(arr[i], arr[j])
            dmat[i, j] = np.float32(dist)
            dmat[j, i] = np.float32(dist)
    return dmat


def _kmedoids_indices(
    arr: np.ndarray,
    scores: np.ndarray,
    k: int,
    distance_mode: str = "dtw",
    max_iter: int = 20,
) -> List[int]:
    """
    Deterministic k-medoids on sequence distance matrix.
    arr: [N, T, J, C]
    scores: [N]
    """
    n = int(arr.shape[0])
    k = int(max(1, min(k, n)))
    if n <= k:
        return list(range(n))

    dmat = _pairwise_distance_matrix(arr, mode=distance_mode)

    # Deterministic init: highest-score sample + farthest-point expansion.
    order = np.argsort(-scores)
    first = int(order[0]) if order.size > 0 else 0
    medoids = [first]
    min_dist = dmat[first].copy()
    min_dist[first] = -1.0
    while len(medoids) < k:
        idx = int(np.argmax(min_dist))
        if idx in medoids:
            break
        medoids.append(idx)
        min_dist = np.minimum(min_dist, dmat[idx])
        min_dist[medoids] = -1.0
    medoids = medoids[:k]

    for _ in range(int(max_iter)):
        # Assign points to nearest medoid.
        assign = np.argmin(dmat[:, medoids], axis=1)
        new_medoids = medoids.copy()
        updated = False
        for ci in range(len(medoids)):
            members = np.where(assign == ci)[0]
            if members.size == 0:
                continue
            intra = dmat[np.ix_(members, members)]
            best_local = int(np.argmin(intra.sum(axis=1)))
            candidate = int(members[best_local])
            if candidate != new_medoids[ci]:
                new_medoids[ci] = candidate
                updated = True
        if not updated:
            break
        medoids = new_medoids

    # Keep order stable for reproducibility: by descending score.
    medoids = sorted(set(medoids), key=lambda x: (-float(scores[x]), int(x)))
    if len(medoids) < k:
        # Fill if dedup removed any index.
        for idx in np.argsort(-scores):
            ii = int(idx)
            if ii not in medoids:
                medoids.append(ii)
            if len(medoids) >= k:
                break
    return medoids[:k]


def build_templates(
    manifest: str,
    target_t: int,
    score_quantile: float,
    template_role: str = "positive",
    score_quantile_low: float = 0.25,
    num_templates: int = 1,
    candidate_pool_max: int = 64,
    select_strategy: str = "diverse",
    distance_mode: str = "dtw",
) -> Tuple[np.ndarray, Dict]:
    train, val, test = load_manifest_splits(manifest)
    all_samples = train + val + test
    if not all_samples:
        raise RuntimeError(f"No samples found in manifest: {manifest}")

    # Keep consistent with create_dataloaders(remap_action_by_action_uid=True).
    uid_set = sorted({str(s.action_uid or f"{s.dataset_id}:{s.action}") for s in all_samples})
    uid_to_idx = {uid: idx for idx, uid in enumerate(uid_set)}
    for s in all_samples:
        uid = str(s.action_uid or f"{s.dataset_id}:{s.action}")
        s.action = int(uid_to_idx[uid])
        s.action_uid = uid

    num_actions = int(len(uid_set))
    probe_seq = _load_resampled(train[0].path if train else all_samples[0].path, target_t)
    _, joints, input_dim = probe_seq.shape
    k_templates = int(max(1, num_templates))
    if k_templates <= 1:
        templates = np.zeros((num_actions, target_t, joints, input_dim), dtype=np.float32)
    else:
        templates = np.zeros((num_actions, k_templates, target_t, joints, input_dim), dtype=np.float32)

    train_by_action: Dict[int, List] = defaultdict(list)
    for s in train:
        train_by_action[int(s.action)].append(s)

    summary = {
        "manifest": str(Path(manifest).resolve()),
        "num_actions": num_actions,
        "sequence_length": int(target_t),
        "num_templates": int(k_templates),
        "candidate_pool_max": int(max(1, candidate_pool_max)),
        "select_strategy": str(select_strategy),
        "distance_mode": str(distance_mode),
        "joints": int(joints),
        "input_dim": int(input_dim),
        "template_role": str(template_role),
        "score_quantile": float(score_quantile),
        "score_quantile_low": float(score_quantile_low),
        "action_uid_map": {str(i): uid for i, uid in enumerate(uid_set)},
        "actions": {},
    }

    for a in range(num_actions):
        samples = train_by_action.get(a, [])
        if not samples:
            summary["actions"][str(a)] = {
                "train_samples": 0,
                "correct_candidates": 0,
                "score_threshold": 0.0,
                "fallback": "no_train_samples",
            }
            continue

        scores = []
        for s in samples:
            ok, score = _safe_score(s)
            if ok:
                scores.append(float(score))
        if scores:
            arr_score = np.asarray(scores, dtype=np.float32)
            threshold = float(np.quantile(arr_score, score_quantile))
            threshold_low = float(np.quantile(arr_score, score_quantile_low))
        else:
            threshold = 0.0
            threshold_low = 0.0

        if str(template_role).lower() == "negative":
            selected = [s for s in samples if _is_incorrect_sample(s, score_threshold_low=threshold_low)]
        else:
            selected = [s for s in samples if _is_correct_sample(s, score_threshold=threshold)]
        fallback = ""
        if not selected:
            fallback = "score_tail1_or_all" if str(template_role).lower() == "negative" else "score_top1_or_all"
            scored = []
            for s in samples:
                ok, score = _safe_score(s)
                if ok:
                    scored.append((score, s))
            if scored:
                scored.sort(key=lambda x: x[0], reverse=(str(template_role).lower() != "negative"))
                selected = [scored[0][1]]
            else:
                selected = samples

        scored = []
        for s in selected:
            ok, score = _safe_score(s)
            scored.append((float(score if ok else 0.0), s))
        scored.sort(key=lambda x: x[0], reverse=(str(template_role).lower() != "negative"))
        if int(candidate_pool_max) > 0 and len(scored) > int(candidate_pool_max):
            scored = scored[: int(candidate_pool_max)]

        seqs = [_load_resampled(s.path, target_t) for _, s in scored]
        seq_scores = np.asarray([x[0] for x in scored], dtype=np.float32)
        if k_templates <= 1:
            templates[a] = np.mean(np.stack(seqs, axis=0), axis=0).astype(np.float32)
            chosen_count = int(len(seqs))
        else:
            arr = np.stack(seqs, axis=0).astype(np.float32)  # [N,T,J,C]
            strategy = str(select_strategy).strip().lower()
            if strategy == "kmedoids":
                idx = _kmedoids_indices(
                    arr=arr,
                    scores=seq_scores,
                    k=k_templates,
                    distance_mode=str(distance_mode).strip().lower(),
                )
            else:
                flat = arr.reshape(arr.shape[0], -1)
                idx = _select_diverse_indices(flat, seq_scores, k=k_templates)
            templates[a, : len(idx)] = arr[idx]
            chosen_count = int(len(idx))
        summary["actions"][str(a)] = {
            "train_samples": len(samples),
            "candidate_samples": len(selected),
            "selected_templates": chosen_count,
            "selected_indices": [int(x) for x in (idx if k_templates > 1 else list(range(chosen_count)))],
            "score_threshold": threshold,
            "score_threshold_low": threshold_low,
            "fallback": fallback,
        }

    return templates, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed action templates from train split.")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--output_npy", required=True, type=str)
    parser.add_argument("--output_json", default="", type=str)
    parser.add_argument("--sequence_length", default=120, type=int)
    parser.add_argument("--score_quantile", default=0.75, type=float)
    parser.add_argument("--score_quantile_low", default=0.25, type=float)
    parser.add_argument("--template_role", default="positive", choices=["positive", "negative"], type=str)
    parser.add_argument("--num_templates", default=1, type=int)
    parser.add_argument("--candidate_pool_max", default=64, type=int)
    parser.add_argument(
        "--select_strategy",
        default="diverse",
        choices=["diverse", "kmedoids"],
        type=str,
        help="How to choose K templates when num_templates > 1.",
    )
    parser.add_argument(
        "--distance_mode",
        default="dtw",
        choices=["dtw", "euclidean"],
        type=str,
        help="Distance mode used by kmedoids strategy.",
    )
    args = parser.parse_args()

    templates, summary = build_templates(
        manifest=args.manifest,
        target_t=int(args.sequence_length),
        score_quantile=float(args.score_quantile),
        template_role=str(args.template_role),
        score_quantile_low=float(args.score_quantile_low),
        num_templates=int(args.num_templates),
        candidate_pool_max=int(args.candidate_pool_max),
        select_strategy=str(args.select_strategy),
        distance_mode=str(args.distance_mode),
    )

    out_npy = Path(args.output_npy).resolve()
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, templates)

    out_json = Path(args.output_json).resolve() if str(args.output_json).strip() else out_npy.with_suffix(".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved template bank: {out_npy}")
    print(f"Saved summary json:  {out_json}")
    print(
        f"Shape={templates.shape} | nonzero_actions="
        f"{sum(1 for i in range(templates.shape[0]) if float(np.abs(templates[i]).sum()) > 0.0)}"
    )


if __name__ == "__main__":
    main()
