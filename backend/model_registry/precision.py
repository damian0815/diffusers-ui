"""What precision a model's weights actually have **on disk**.

Why this exists (diffusers-ui-qt8): a checkpoint whose component ``config.json``
carries a ``quantization_config`` is *already* quantized, and diffusers applies
that config during ``from_pretrained`` by itself. Measured on diffusers 0.43 /
torchao 0.18:

- passing a ``quantization_config`` to such a model does **not** raise — the
  request is silently dropped and the params come back as ``Int8Tensor`` anyway;
- ``dtype=torch.bfloat16`` does **not** expand it either (diffusers' cast skips
  tensor subclasses).

So the app's Quantization dropdown can state something the weights are not, and
the gallery metadata plus the user's VRAM expectations inherit the lie. The
upshot for callers: once a repo ships quantized weights, the precision is fixed
in BOTH directions — it cannot be raised (the information is gone) nor lowered
(bnb/torchao need a dense module to quantize). Detection therefore drives a
read-only chip in the UI and a hard refusal in the loader.

Detection is deliberately **disk-only, never network**: an HF repo id is resolved
with ``local_files_only=True`` and any miss (not downloaded yet, gated, offline)
returns ``None`` so the caller falls back to the editable control. A model that
is not on disk yet has no on-disk precision to report.

No ``torch`` import at module load, matching ``bases.py``/``scanner.py`` so this
stays cheap to call from API handlers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: Pipeline subfolders whose precision the UI's single quantization control
#: speaks for. The VAE is excluded on purpose: the loaders never quantize it
#: (AGENTS.md), so reporting ``vae: FP32`` would only add noise to the chip.
PROBED_COMPONENTS: tuple[str, ...] = ("transformer", "unet", "text_encoder", "text_encoder_2")

#: ``quant_type`` class-name fragments → the short label the UI shows. Checked in
#: order, on the serialized ``_type`` strings torchao/transformers write.
_QUANT_LABEL_BY_FRAGMENT: tuple[tuple[str, str], ...] = (
    ("Int8WeightOnly", "INT8"),
    ("Int8Dynamic", "INT8"),
    ("Int8Static", "INT8"),
    ("Int4WeightOnly", "INT4"),
    ("Float8", "FP8"),
    ("Fp8", "FP8"),
    ("nf4", "INT4"),
    ("load_in_4bit", "INT4"),
)

#: safetensors header dtype strings → dense labels.
_DENSE_LABEL_BY_DTYPE: dict[str, str] = {
    "BF16": "BF16", "F16": "FP16", "F32": "FP32", "F64": "FP64",
}


@dataclass(frozen=True)
class Precision:
    """Aggregated on-disk precision of the probed components.

    ``label`` is what the chip shows: a single token when every probed component
    agrees (``"INT8 (torchao)"``), otherwise component-qualified parts joined
    with ``" · "`` (mixed-precision repos exist — quantized DiT, dense encoder).
    ``quantized`` is the flag callers branch on: True means the value is fixed by
    the weights, so the control is read-only and a contradicting quantization
    request must be refused. ``bits`` is the set of width tokens the quantized
    components carry (``{"INT8"}``), which is what a request is compared against.
    """
    label: str
    quantized: bool
    #: per-component detail, e.g. {"transformer": "INT8 (torchao)", "text_encoder": "BF16"}
    components: dict[str, str]
    #: the quantizer family when quantized ("torchao", "bitsandbytes", "fp8"), else None
    method: str | None = None
    #: width tokens of the quantized components ("INT8", "INT4", "FP8", …)
    bits: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "precision": self.label,
            "precision_locked": self.quantized,
            "precision_components": self.components,
        }


def _classify_quantizer(quant_cfg: dict) -> tuple[str, str] | None:
    """(method, label) for one component's ``quantization_config``, or None."""
    method = str(quant_cfg.get("quant_method") or "").lower() or None
    if method is None:
        return None
    blob = json.dumps(quant_cfg)
    for fragment, bits in _QUANT_LABEL_BY_FRAGMENT:
        if fragment in blob:
            return method, f"{bits} ({method})"
    # An unknown quantizer is still a locked one: the weights are not dense.
    return method, f"quantized ({method})"


def _storage_label(component_dir: Path) -> str | None:
    """How one component's weights are stored, read from the safetensors header.

    The header is a length prefix plus JSON at the start of the file, so this
    costs a few KB even for a 25 GB shard. ``config.json``'s ``dtype`` field is
    not used: it records what the *converter* wrote, and for SD-era repos it is
    frequently absent.

    U32/I32 ``.weight`` tensors mean the MLX-affine packing (see
    ``mlx_affine.py``). That is reported as information only — those repos are
    NOT locked, because this app's loader dequantizes them and can then deliver
    either bf16 or torchao int8, unlike a diffusers-serialized quantizer which
    the loader applies invisibly and cannot undo.
    """
    for shard in sorted(component_dir.glob("*.safetensors")):
        try:
            with open(shard, "rb") as fh:
                header_len = int.from_bytes(fh.read(8), "little")
                if header_len <= 0 or header_len > 64 * 2**20:
                    continue
                header = json.loads(fh.read(header_len))
        except (OSError, ValueError):
            continue
        dtypes = {str(meta.get("dtype"))
                  for name, meta in header.items()
                  if isinstance(meta, dict) and name.endswith(".weight")}
        if dtypes & {"U32", "I32"}:
            return "INT8 (MLX-affine)"
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            label = _DENSE_LABEL_BY_DTYPE.get(str(meta.get("dtype")))
            if label:
                return label
    return None


def resolve_dir(source: str, source_type: str, hf_api_key: str | None = None) -> Path | None:
    """Local directory of a model source, without ever touching the network."""
    path = Path(source)
    if source_type == "local_path" or path.is_dir():
        return path if path.is_dir() else None
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(
            source, local_files_only=True, token=hf_api_key or None))
    except Exception:
        return None


def detect_precision(source: str, source_type: str,
                     hf_api_key: str | None = None) -> Precision | None:
    """Precision of the weights already on disk, or None when undeterminable.

    None means "say nothing": not cached yet, an unreadable config, or a legacy
    layout with no component subfolders. Callers then keep the editable control
    rather than showing a confident-but-unverified chip.
    """
    root = resolve_dir(source, source_type, hf_api_key)
    if root is None:
        return None

    components: dict[str, str] = {}
    methods: set[str] = set()
    bits: set[str] = set()
    quantized = False
    for sub in PROBED_COMPONENTS:
        component_dir = root / sub
        if not component_dir.is_dir():
            continue
        config = component_dir / "config.json"
        quant_cfg = None
        if config.is_file():
            try:
                with open(config, encoding="utf-8") as fh:
                    quant_cfg = json.load(fh).get("quantization_config")
            except (OSError, ValueError):
                quant_cfg = None
        if isinstance(quant_cfg, dict):
            classified = _classify_quantizer(quant_cfg)
            if classified:
                method, label = classified
                components[sub] = label
                methods.add(method)
                # "INT8 (torchao)" -> "INT8"; the unknown-quantizer label has no width.
                bits.add(label.split(" ")[0])
                quantized = True
                continue
        dense = _storage_label(component_dir)
        if dense:
            components[sub] = dense

    if not components:
        return None
    if len(set(components.values())) == 1:
        label = next(iter(components.values()))
    else:
        label = " · ".join(f"{name} {value}" for name, value in components.items())
    return Precision(
        label=label,
        quantized=quantized,
        components=components,
        method=sorted(methods)[0] if len(methods) == 1 else (",".join(sorted(methods)) if methods else None),
        bits=tuple(sorted(bits)),
    )


def quant_request_conflict(entry_quantization: str | None, precision: Precision | None) -> str | None:
    """Error message when a requested quantization contradicts the disk.

    Compared against the *widths actually stored*, not the display label, because
    a mixed repo labels itself ``"transformer INT8 (torchao) · text_encoder
    BF16"``. An identical request (``"int8"`` against all-INT8 weights) is a
    harmless no-op — diffusers ignores it — so it is allowed through rather than
    blocking an entry created before detection existed. Anything else is refused:
    it cannot do what the user asked, and letting it stand means silently running
    something else.
    """
    if precision is None or not precision.quantized or not entry_quantization:
        return None
    want = entry_quantization.upper()
    if precision.bits and all(bit.startswith(want) for bit in precision.bits):
        return None
    # Labels with no width token at all (an unrecognized quantizer) fall through
    # to the refusal below, which is the honest outcome: nothing can be promised.
    return (
        f"{entry_quantization!r} cannot be applied: these weights are already "
        f"{precision.label} on disk. Set Quantization to none to load them as-is."
    )
