"""BSF — Block-Sparse Featurizer explorer for diffusers-ui (diffusers-ui-fmq).

Offline harvesting/training happen via ``scripts/`` CLIs; the app serves
inspection and causal steering from checkpoints written by
:mod:`backend.bsf.checkpoint`.
"""

from backend.bsf.model import (
    BSFConfig,
    BlockSparseFeaturizer,
    BSFOutput,
    apply_block_steering,
    rotation_matrix_2d,
    SteeringSpec,
)
from backend.bsf.checkpoint import (
    LoadedBSFRun,
    list_bsf_runs,
    load_bsf_checkpoint,
    save_bsf_checkpoint,
)
from backend.bsf.hooks import (
    CaptureBuffer,
    LayerHookAdapter,
    SanaHookAdapter,
    hook_adapter_for_base,
)
from backend.bsf.harvester import (
    ActivationHarvester,
    CaptionImageSource,
    CompanionCaptionParser,
    FolderCaptionSource,
    GalleryBoardSource,
    HarvestConfig,
)

__all__ = [
    "BSFConfig",
    "BSFOutput",
    "ActivationHarvester",
    "BlockSparseFeaturizer",
    "CaptionImageSource",
    "CaptureBuffer",
    "CompanionCaptionParser",
    "FolderCaptionSource",
    "GalleryBoardSource",
    "HarvestConfig",
    "LayerHookAdapter",
    "LoadedBSFRun",
    "SanaHookAdapter",
    "SteeringSpec",
    "apply_block_steering",
    "hook_adapter_for_base",
    "list_bsf_runs",
    "load_bsf_checkpoint",
    "rotation_matrix_2d",
    "save_bsf_checkpoint",
]
