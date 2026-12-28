"""BSF — Block-Sparse Featurizer explorer for diffusers-ui (diffusers-ui-fmq).

Offline harvesting/training happen via ``scripts/`` CLIs; the app serves
inspection and causal steering from checkpoints written by
:mod:`backend.bsf.checkpoint`.

Exports are lazy (PEP 562) so importing ``backend.bsf.errors`` on a thin
client without PyTorch does not eagerly pull in ``torch``.
"""
from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BSFConfig": ("backend.bsf.model", "BSFConfig"),
    "BlockSparseFeaturizer": ("backend.bsf.model", "BlockSparseFeaturizer"),
    "BSFOutput": ("backend.bsf.model", "BSFOutput"),
    "apply_block_steering": ("backend.bsf.model", "apply_block_steering"),
    "rotation_matrix_2d": ("backend.bsf.model", "rotation_matrix_2d"),
    "SteeringSpec": ("backend.bsf.model", "SteeringSpec"),
    "LoadedBSFRun": ("backend.bsf.checkpoint", "LoadedBSFRun"),
    "list_bsf_runs": ("backend.bsf.checkpoint", "list_bsf_runs"),
    "load_bsf_checkpoint": ("backend.bsf.checkpoint", "load_bsf_checkpoint"),
    "save_bsf_checkpoint": ("backend.bsf.checkpoint", "save_bsf_checkpoint"),
    "CaptureBuffer": ("backend.bsf.hooks", "CaptureBuffer"),
    "LayerHookAdapter": ("backend.bsf.hooks", "LayerHookAdapter"),
    "SanaHookAdapter": ("backend.bsf.hooks", "SanaHookAdapter"),
    "hook_adapter_for_base": ("backend.bsf.hooks", "hook_adapter_for_base"),
    "ActivationHarvester": ("backend.bsf.harvester", "ActivationHarvester"),
    "CaptionImageSource": ("backend.bsf.harvester", "CaptionImageSource"),
    "CompanionCaptionParser": ("backend.bsf.harvester", "CompanionCaptionParser"),
    "FolderCaptionSource": ("backend.bsf.harvester", "FolderCaptionSource"),
    "GalleryBoardSource": ("backend.bsf.harvester", "GalleryBoardSource"),
    "HarvestConfig": ("backend.bsf.harvester", "HarvestConfig"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
