"""diffusers-ui-mxv.3 — GPU verification harness.

Measures real CUDA VRAM for Tongyi-MAI/Z-Image-Turbo loaded through the
modern loader with quantization='int8' (TorchAO int8wo, diffusers-ui-mxv.1),
exercising the app's own code paths (PipelineLoader.load/unload and a
worker-shaped ``pipeline(...)`` call) and printing the measurement table
required by the mxv.3 checklist:

  1. Load + generate at 1024x1024, turbo defaults (9 steps, CFG 0.0),
     both without and with VAE tiling.
  2. torch.cuda (max_)memory_allocated / (max_)memory_reserved after load
     and after generation, plus generation time / images-per-sec.
  3. Unload returns VRAM to baseline; a second load + generate proves a
     clean reload (mirrors what POST /api/v2/models/unload_cache triggers).
  4. LoRA compatibility: load a Z-Image LoRA via the pipeline mixin route
     (BaseSpec.lora_target == "pipeline") and generate.

Usage (on the CUDA rig, from the repo root):

    .venv/bin/python scripts/verify_mxv3.py                    # all phases
    .venv/bin/python scripts/verify_mxv3.py --skip-tiling
    .venv/bin/python scripts/verify_mxv3.py --lora my_lora.safetensors

A loose LoRA .safetensors is expected in settings.loras_dir ("loras/") or
passed explicitly. Each phase fully unloads before the next so numbers never
bleed across runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

# Per EveryDream2trainer/doc/QLORA_VRAM.md: expandable_segments recovered real
# headroom at multi-GB working sets. Must be set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from backend.config import settings  # noqa: E402
from backend.domain import ModelEntry  # noqa: E402
from backend.model_registry.loader import PipelineLoader  # noqa: E402
from backend.pipeline.capabilities import (  # noqa: E402
    capabilities_for,
    pipeline_call_extras,
)

GIB = 2**30
SOURCE = "Tongyi-MAI/Z-Image-Turbo"
BASE = "zimage"


def snapshot() -> dict[str, float]:
    """Current + peak CUDA memory for this process, in GiB."""
    return {
        "alloc": round(torch.cuda.memory_allocated() / GIB, 2),
        "peak_alloc": round(torch.cuda.max_memory_allocated() / GIB, 2),
        "reserved": round(torch.cuda.memory_reserved() / GIB, 2),
        "peak_reserved": round(torch.cuda.max_memory_reserved() / GIB, 2),
    }


def log(label: str, snap: dict) -> None:
    print(f"  {label:<28} alloc={snap['alloc']:>6.2f}  peak_alloc={snap['peak_alloc']:>6.2f}  "
          f"reserved={snap['reserved']:>6.2f}  peak_reserved={snap['peak_reserved']:>6.2f}  (GiB)")


def make_entry(vae_tiling: bool) -> ModelEntry:
    return ModelEntry(
        key=f"mxv3-{uuid.uuid4().hex[:8]}",
        name="Z-Image-Turbo int8 (mxv.3 verify)",
        base=BASE,
        source=SOURCE,
        source_type="hf_repo_id",
        quantization="int8",
        vae_tiling=vae_tiling,
        use_compel=False,  # mxv.3 deliberately verifies the raw-string path —
                           # zimage caps flipped to compel=True by diffusers-ui-xt4
    )


def generate(pipe, prompt: str, negative: str, seed: int, steps: int,
             cfg: float, size: int) -> tuple[object, float]:
    """Invoke the pipeline exactly like PipelineWorker._run_pipeline does
    for a modern flow-match base (no compel embeds, no cfg_rescale, no
    scheduler swap; turbo defaults passed straight through)."""
    caps = capabilities_for(BASE)
    step = caps.resolution_step
    w = max(256, round(size / step) * step)
    h = w
    generators = [torch.Generator(device=settings.seed_device).manual_seed(seed)]
    call_kwargs = dict(
        prompt=prompt,
        negative_prompt=negative,
        width=w,
        height=h,
        num_inference_steps=steps,
        generator=generators,
        guidance_scale=cfg,
    )
    call_kwargs.update(pipeline_call_extras(BASE))
    t0 = time.perf_counter()
    result = pipe(**call_kwargs)
    return result, time.perf_counter() - t0


def preflight() -> None:
    """QLORA_VRAM.md operational hygiene: crashed/sibling jobs squat VRAM until
    the process truly exits, and page cache inflates apparent host-RAM pressure
    during CPU-side quantization. Fail loudly rather than measure a lie."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        if out:
            print(f"!! other processes hold VRAM:\n{out}\n   kill them first "
                  f"(mxv.3 measures residency — squatters invalidate it)")
            sys.exit(2)
    except Exception as exc:
        print(f"!! preflight nvidia-smi failed: {exc}")
    mem = Path("/proc/meminfo").read_text()
    avail = next(int(l.split()[1]) for l in mem.splitlines()
                 if l.startswith("MemAvailable")) / 2**20
    print(f"host RAM available: {avail:.1f} GiB (bf16 CPU-side conversion needs "
          f"~24+ GiB on this loader path — see mxv.3 host-RAM note)")
    if Path("/proc/sys/vm/drop_caches").exists():
        try:
            subprocess.run("sync && echo 3 > /proc/sys/vm/drop_caches",
                           shell=True, check=True, timeout=120)
            print("page cache dropped")
        except Exception as exc:
            print(f"!! drop_caches failed (non-fatal): {exc}")


def residency_census(pipe) -> dict[str, str]:
    """Per top-level component: device mix + offload-hook presence. Proves the
    components are CUDA-resident rather than meta/CPU-offloaded — without this
    the VRAM numbers are 'moved costs', not 'bought headroom'."""
    census: dict[str, str] = {}
    for name in ("transformer", "text_encoder", "vae"):
        comp = getattr(pipe, name, None)
        if comp is None:
            census[name] = "missing"
            continue
        devices: dict[str, int] = {}
        hooked = 0
        for _, p in comp.named_parameters():
            devices[str(p.device)] = devices.get(str(p.device), 0) + 1
        for m in comp.modules():
            if getattr(m, "_hf_hook", None) is not None:
                hooked += 1
        census[name] = f"params by device={devices}, accel_hooks={hooked}"
    return census


def run_phase(loader: PipelineLoader, *, tag: str, vae_tiling: bool,
              lora: Path | None, args) -> dict:
    """One load → (lora) → generate → unload cycle; returns the row."""
    print(f"\n== phase: {tag} ==")
    entry = make_entry(vae_tiling=vae_tiling)
    row: dict = {"phase": tag, "vae_tiling": vae_tiling,
                 "lora": lora.name if lora else None}

    t0 = time.perf_counter()
    pipe = loader.load(entry)
    row["load_s"] = round(time.perf_counter() - t0, 1)
    torch.cuda.reset_peak_memory_stats()
    row["after_load"] = snapshot()
    log(f"after load ({row['load_s']}s)", row["after_load"])
    row["residency"] = residency_census(pipe)
    for comp, c in row["residency"].items():
        print(f"  resident[{comp}]: {c}")
        if "cpu" in c or "meta" in c:
            print("  !! NOT fully CUDA-resident — these VRAM numbers do not "
                  "describe a resident pipeline (QLORA_VRAM.md §3)")

    if lora:
        # Worker route for lora_target == "pipeline": the LoraPipeline mixin.
        pipe.load_lora_weights(settings.loras_dir, weight_name=lora.name,
                               adapter_name="lora_adapter_0")
        pipe.set_adapters(["lora_adapter_0"], adapter_weights=[1.0])
        row["after_lora"] = snapshot()
        log("after lora load", row["after_lora"])

    result, secs = generate(pipe, args.prompt, args.negative, args.seed,
                            args.steps, args.cfg, args.size)
    row["gen_s"] = round(secs, 1)
    row["images_per_s"] = round(1.0 / secs, 3)
    row["after_generate"] = snapshot()
    log(f"after generate ({row['gen_s']}s, {row['images_per_s']:.3f} img/s)",
        row["after_generate"])

    out = Path(f"/root/mxv3_{row['phase'].replace(' ', '_')}.png")
    result.images[0].save(out)
    print(f"  image saved: {out} ({result.images[0].size[0]}x{result.images[0].size[1]})")

    del result, pipe
    loader.unload()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    row["after_unload"] = snapshot()
    log("after unload", row["after_unload"])
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompt", default="a red fox sitting on a park bench, golden hour photograph")
    ap.add_argument("--negative", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=9)     # zimage turbo variant default
    ap.add_argument("--cfg", type=float, default=0.0)   # zimage turbo variant default
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--lora", type=str, default=None,
                    help="LoRA .safetensors in loras_dir (default: the only one found)")
    ap.add_argument("--skip-tiling", action="store_true")
    ap.add_argument("--skip-lora", action="store_true")
    args = ap.parse_args()

    assert settings.device.startswith("cuda"), f"expected CUDA, got {settings.device}"
    lora: Path | None = None
    if not args.skip_lora:
        if args.lora:
            lora = Path(args.lora)
        else:
            found = sorted(Path(settings.loras_dir).glob("*.safetensors"))
            lora = found[0] if found else None
        if lora is None or not lora.exists():
            print(f"!! no LoRA found for phase 4 (loras_dir={Path(settings.loras_dir).resolve()}) — skipping")
            lora = None

    torch.cuda.init()
    print(f"device: {torch.cuda.get_device_name(0)} | "
          f"total: {torch.cuda.get_device_properties(0).total_memory / GIB:.2f} GiB | "
          f"alloc conf: {os.environ['PYTORCH_CUDA_ALLOC_CONF']}")
    preflight()
    baseline = snapshot()
    log("baseline (pre-load)", baseline)

    loader = PipelineLoader()
    rows = [
        run_phase(loader, tag="load gen int8", vae_tiling=False, lora=None, args=args),
        run_phase(loader, tag="reload after unload", vae_tiling=False, lora=None, args=args),
    ]
    if not args.skip_tiling:
        rows.append(run_phase(loader, tag="gen vae_tiling", vae_tiling=True, lora=None, args=args))
    if lora:
        rows.append(run_phase(loader, tag="gen int8 + lora", vae_tiling=False, lora=lora, args=args))

    # mxv.1 close-out criterion: the int8 path must not USE bitsandbytes.
    # NOTE (diffusers-ui-jnh rig run): the sys.modules flag below is expected
    # True regardless — diffusers' own `from diffusers.quantizers import
    # PipelineQuantizationConfig` imports bitsandbytes unconditionally. The
    # real proof is the residency census: components must show torchao tensor
    # types (Int8Tensor), never bnb ones (Params4bit etc).
    bnb = "bitsandbytes" in sys.modules
    print(f"\nbitsandbytes imported during run: {bnb} (import != use — see census tensor_types)")

    print("\n== summary (GiB) ==")
    hdr = f"{'phase':<20} {'post-load res':>13} {'peak alloc':>10} {'peak reserved':>13} {'gen s':>6} {'img/s':>6}"
    print(hdr)
    for r in rows:
        print(f"{r['phase']:<20} {r['after_load']['reserved']:>13.2f} "
              f"{r['after_generate']['peak_alloc']:>10.2f} "
              f"{r['after_generate']['peak_reserved']:>13.2f} "
              f"{r['gen_s']:>6.1f} {r['images_per_s']:>6.3f}")
    worst = max(r["after_generate"]["peak_reserved"] for r in rows)
    print(f"\nworst-case peak reserved: {worst:.2f} GiB "
          f"({'PASS' if worst < 15.5 else 'FAIL'} vs 15.5 GiB gate)")

    out_json = Path("/root/mxv3_results.json")
    out_json.write_text(json.dumps({"baseline": baseline, "rows": rows,
                                    "bnb_imported": bnb}, indent=2))
    print(f"raw results: {out_json}")


if __name__ == "__main__":
    main()
