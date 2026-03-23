"""Dataset-specific manifest adapter registry."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fusionaqa.data.adapters.fitness_aqa import build_fitness_aqa_manifest_rows
from fusionaqa.data.adapters.uiprmd import build_uiprmd_manifest_rows

try:
    from fusionaqa.data.adapters.kimore import build_kimore_manifest_rows  # type: ignore
except Exception:
    build_kimore_manifest_rows = None


BuildFn = Callable[[Dict[str, Any]], List[Dict[str, Any]]]


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    required_args: Tuple[str, ...]
    root_arg: Optional[str]
    build_rows: BuildFn


def _missing_builder(message: str) -> BuildFn:
    def _raise(_: Dict[str, Any]) -> List[Dict[str, Any]]:
        raise RuntimeError(message)

    return _raise


def _build_uiprmd(options: Dict[str, Any]) -> List[Dict[str, Any]]:
    return build_uiprmd_manifest_rows(
        options["uiprmd_root"],
        num_bins=int(options.get("num_bins", 5)),
    )


def _build_fitness(options: Dict[str, Any]) -> List[Dict[str, Any]]:
    return build_fitness_aqa_manifest_rows(
        options["fitness_root"],
        options["fitness_pose_root"],
    )


def _build_kimore(options: Dict[str, Any]) -> List[Dict[str, Any]]:
    if build_kimore_manifest_rows is None:
        raise RuntimeError("KiMoRe adapter is unavailable. Implement src/fusionaqa/data/adapters/kimore.py first.")
    return build_kimore_manifest_rows(
        options["kimore_root"],
        num_bins=int(options.get("num_bins", 5)),
        score_source=str(options.get("kimore_score_source", "ts")),
        score_max=float(options.get("kimore_score_max", 0.0)),
    )


def get_adapter_registry() -> Dict[str, AdapterSpec]:
    registry: Dict[str, AdapterSpec] = {
        "uiprmd": AdapterSpec(
            name="uiprmd",
            required_args=("uiprmd_root",),
            root_arg="uiprmd_root",
            build_rows=_build_uiprmd,
        ),
        "fitness_aqa": AdapterSpec(
            name="fitness_aqa",
            required_args=("fitness_root", "fitness_pose_root"),
            root_arg="fitness_pose_root",
            build_rows=_build_fitness,
        ),
        "kimore": AdapterSpec(
            name="kimore",
            required_args=("kimore_root",),
            root_arg="kimore_root",
            build_rows=_build_kimore if build_kimore_manifest_rows is not None else _missing_builder(
                "KiMoRe root was provided but kimore adapter is unavailable. "
                "Please add src/fusionaqa/data/adapters/kimore.py."
            ),
        ),
    }
    return registry


def resolve_enabled_adapters(options: Dict[str, Any]) -> List[AdapterSpec]:
    enabled: List[AdapterSpec] = []
    for spec in get_adapter_registry().values():
        if all(str(options.get(arg, "")).strip() for arg in spec.required_args):
            enabled.append(spec)
    return enabled


def resolve_root(spec: AdapterSpec, options: Dict[str, Any]) -> Optional[Path]:
    if not spec.root_arg:
        return None
    raw = str(options.get(spec.root_arg, "")).strip()
    if not raw:
        return None
    return Path(raw).resolve()


__all__ = [
    "AdapterSpec",
    "get_adapter_registry",
    "resolve_enabled_adapters",
    "resolve_root",
]
