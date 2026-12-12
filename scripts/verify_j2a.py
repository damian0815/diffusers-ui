"""diffusers-ui-j2a — TAE-family tiny-decoder preview A/B on a live CUDA rig.

For each sampled denoising step the script captures the scheduler's x̂₀
estimate through the SAME stash wrapper the production worker installs, then
decodes it twice — through the base's tiny-decoder variant (taef1/taef2/
taew21) and through the full-VAE reference path — and reports:

  1. per-frame PSNR(tiny, vae)          — subject/colours must match (the
     tiny frames are legitimately softer on detail, so absolute PSNR is
     ~15-22, not photo-identical);
  2. pipeline.vae.decode call count     — must be 0 during every tiny decode
     (the whole point: previews no longer lean on the full VAE);
  3. decode ms/frame for both paths     — the cost bar (~25 ms tiny at 1024);
  4. a side-by-side grid image          — human eyeball check (openmoss: NOT
     dark/oversaturated ⇒ bn inversion handled correctly; krea2: recognizable
     by ~step 3).

SHARED-GPU NOTE: like verify_jnh.py this assumes a squatter may appear —
free-VRAM gate at phase start, foreign-apps logged, OOM classified by
comparing footprints.

Usage (on the CUDA rig, from the repo root):

    .venv/bin/python scripts/verify_j2a.py                          # zimage/taef1
    .venv/bin/python scripts/verify_j2a.py --base krea2 --source krea/Krea-2-Raw \
        --hf-key hf_xxx --quantization int8
    .venv/bin/python scripts/verify_j2a.py --base openmoss \
        --source OpenMOSS-Team/MOSS-Image-Base --quantization int8

Writes /root/j2a_<base>_results.json + /root/j2a_<base>_grid.jpg.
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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from backend.config import settings  # noqa: E402
from backend.domain import ModelEntry  # noqa: E402
from backend.model_registry.bases import spec_for  # noqa: E402
from backend.model_registry.loader import PipelineLoader  # noqa: E402
from backend.pipeline import preview as preview_module  # noqa: E402
from backend.pipeline.preview import latents_to_preview_image  # noqa: E402
from backend.pipeline.worker import _flow_match_x0_estimate  # noqa: E402
from backend.pipeline.capabilities import pipeline_call_extras  # noqa: E402

GIB = 2**30


def free_vram_gib() -> float:
    used = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip()
    total = torch.cuda.get_device_properties(0).total_memory / GIB
    return total - float(used) / 2**10


def foreign_compute_apps() -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip()
    me = os.getpid()
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        pid, mem = [p.strip() for p in line.split(",")]
        if int(pid) != me:
            rows.append(f"pid {pid}: {int(mem)} MiB")
    return rows


def jpeg_to_tensor(data: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8) \
        .view(img.size[1], img.size[0], 3).permute(2, 0, 1)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:   # taew21 frames are capped at 512px long edge
        b = torch.nn.functional.interpolate(
            b.float().unsqueeze(0), size=a.shape[-2:],
            mode="bilinear", align_corners=False).squeeze(0).byte()
    mse = torch.nn.functional.mse_loss(a.float(), b.float()).item()
    return 999.0 if mse == 0 else 10.0 * torch.log10(torch.tensor(255.0 ** 2 / mse)).item()


def run(args) -> dict:
    spec = spec_for(args.base)
    variant = spec.capabilities.preview_variant
    assert variant in preview_module._TINY_VARIANTS, f"{args.base} has no tiny variant"

    print(f"base={args.base} variant={variant} source={args.source}")
    foreign = foreign_compute_apps()
    free = free_vram_gib()
    print(f"free VRAM {free:.2f} GiB | foreign apps: {foreign or 'none'}")
    if free < args.min_free_gib:
        print(f"!! {free:.2f} < {args.min_free_gib} GiB gate — re-run when the "
              f"card has headroom.")
        sys.exit(3)

    entry = ModelEntry(
        key=f"j2a-{uuid.uuid4().hex[:8]}", name=f"j2a verify {args.base}",
        base=args.base, source=args.source, source_type="hf_repo_id",
        quantization=args.quantization or None,
        hf_api_key=args.hf_key or None, vae_tiling=True, use_compel=False,
    )
    loader = PipelineLoader()
    t0 = time.perf_counter()
    pipe = loader.load(entry)
    print(f"loaded in {time.perf_counter() - t0:.1f}s")

    # --- instrument: vae.decode call counter (acceptance criterion 2) -------
    vae_calls = {"during_tiny": 0, "total": 0}
    orig_vae_decode = pipe.vae.decode

    def _counting_decode(*a, **kw):
        vae_calls["total"] += 1
        if vae_calls.get("mark"):
            vae_calls["during_tiny"] += 1
        return orig_vae_decode(*a, **kw)

    pipe.vae.decode = _counting_decode

    # --- instrument: x̂₀ stash + per-step double decode (worker's own math) -
    step = spec.capabilities.resolution_step
    w = h = max(256, round(args.size / step) * step)
    frames: list[dict] = []

    def capture(x0, n: int) -> None:
        # tiny path exercised DIRECTLY first, with the vae-decode counter armed
        # — acceptance criterion 2 (must stay 0) — and timed.
        t = time.perf_counter()
        vae_calls["mark"] = True
        tiny = preview_module._latents_to_tiny_image(
            x0, variant=variant, pipeline=pipe, height=h, width=w)
        vae_calls["mark"] = False
        tiny_ms = (time.perf_counter() - t) * 1000
        tiny_fell_back = tiny is None
        if tiny_fell_back:  # run the production fallback chain anyway
            tiny = latents_to_preview_image(
                x0, variant=variant, pipeline=pipe, height=h, width=w)
        t = time.perf_counter()
        vae = latents_to_preview_image(
            x0, variant="vae", pipeline=pipe, height=h, width=w)
        vae_ms = (time.perf_counter() - t) * 1000
        frames.append({
            "step": n,
            "psnr_tiny_vs_vae": round(psnr(jpeg_to_tensor(tiny), jpeg_to_tensor(vae)), 2),
            "tiny_ms": round(tiny_ms, 1),
            "vae_ms": round(vae_ms, 1),
            "tiny_bytes": len(tiny),
            "vae_bytes": len(vae),
            "tiny_fell_back": tiny_fell_back,
            "_tiny": tiny, "_vae": vae,
        })
        print(f"  step {n:>2}: PSNR={frames[-1]['psnr_tiny_vs_vae']:>6} "
              f"tiny={tiny_ms:>6.1f}ms vae={vae_ms:>6.1f}ms"
              f"{'  [TINY FAILED -> fallback]' if tiny_fell_back else ''}")

    counter = {"n": 0}
    orig_step = pipe.scheduler.step

    def _wrapped_step(model_output, timestep, sample, *a, **kw):
        x0 = _flow_match_x0_estimate(pipe.scheduler, model_output, timestep, sample)
        out = orig_step(model_output, timestep, sample, *a, **kw)
        if x0 is not None:
            pipe.scheduler._last_pred_original_sample = x0
        counter["n"] += 1
        if counter["n"] % args.every == 0:
            src = x0 if x0 is not None else sample
            capture(src[:1].to(torch.device(settings.device)), counter["n"])
        return out

    pipe.scheduler.step = _wrapped_step

    try:
        gen = torch.Generator(device=settings.seed_device).manual_seed(args.seed)
        kwargs = dict(
            prompt=args.prompt, negative_prompt="", width=w, height=h,
            num_inference_steps=args.steps, generator=gen,
            guidance_scale=args.cfg,
        )
        kwargs.update(pipeline_call_extras(args.base))
        # No pipeline callback needed: capture rides the scheduler wrapper —
        # identical shape to the worker, and the only hook openmoss offers.
        t0 = time.perf_counter()
        result = pipe(**kwargs)
        secs = time.perf_counter() - t0
    finally:
        pipe.scheduler.step = orig_step
        pipe.vae.decode = orig_vae_decode

    result.images[0].save(f"/root/j2a_{args.base}_final.png")
    print(f"generated in {secs:.1f}s; final image saved")

    # --- side-by-side grid --------------------------------------------------
    from PIL import ImageDraw
    tiles = []
    for f in frames:
        row = []
        for tag, blob in (("tiny", f["_tiny"]), ("vae", f["_vae"])):
            im = Image.open(io.BytesIO(blob)).convert("RGB")
            im.thumbnail((256, 256))
            canvas = Image.new("RGB", (256, 272), "white")
            canvas.paste(im, ((256 - im.size[0]) // 2, 0))
            ImageDraw.Draw(canvas).text((4, 258), f"step {f['step']} {tag}", fill="black")
            row.append(canvas)
        tiles.append(tuple(row))
    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (512 * cols, 272 * rows), "white")
    for i, (tiny_t, vae_t) in enumerate(tiles):
        x, y = (i % cols) * 512, (i // cols) * 272
        grid.paste(tiny_t, (x, y))
        grid.paste(vae_t, (x + 256, y))
    grid.save(f"/root/j2a_{args.base}_grid.jpg", quality=90)
    print(f"grid saved: /root/j2a_{args.base}_grid.jpg (tiny | vae pairs)")

    for f in frames:
        f.pop("_tiny"); f.pop("_vae")
    fell_back = sum(1 for f in frames if f["tiny_fell_back"])
    out = {
        "base": args.base, "variant": variant, "source": args.source,
        "quantization": args.quantization, "size": w, "steps": args.steps,
        "seed": args.seed, "gen_s": round(secs, 1), "frames": frames,
        "vae_decode_calls_during_tiny_path": vae_calls["during_tiny"],
        "tiny_decode_failures": fell_back,
    }
    Path(f"/root/j2a_{args.base}_results.json").write_text(json.dumps(out, indent=2))
    verdict = "PASS" if vae_calls["during_tiny"] == 0 and frames and not fell_back else "FAIL"
    print(f"\nvae.decode during tiny path: {vae_calls['during_tiny']} (must be 0) | "
          f"tiny decode failures: {fell_back} => {verdict}")
    print(f"raw results: /root/j2a_{args.base}_results.json")
    loader.unload()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="zimage", choices=["zimage", "krea2", "openmoss"])
    ap.add_argument("--source", default=None, help="HF repo id (default per base)")
    ap.add_argument("--hf-key", default=None, help="HF token (krea2 is gated)")
    ap.add_argument("--quantization", default=None, choices=[None, "int8", "int4"],
                    help="loader quantization for memory-tight rigs")
    ap.add_argument("--prompt", default="a red fox sitting on a park bench, golden hour photograph")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=None, help="default: base spec default")
    ap.add_argument("--cfg", type=float, default=None, help="default: base spec default")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--every", type=int, default=1, help="capture every N steps")
    ap.add_argument("--min-free-gib", type=float, default=13.0)
    args = ap.parse_args()

    defaults = {
        "zimage": ("Tongyi-MAI/Z-Image-Turbo", 9, 0.0),
        "krea2": ("krea/Krea-2-Raw", 28, 4.5),
        "openmoss": ("OpenMOSS-Team/MOSS-Image-Base", 50, 3.0),
    }
    src, steps, cfg = defaults[args.base]
    args.source = args.source or src
    args.steps = args.steps or steps
    args.cfg = args.cfg if args.cfg is not None else cfg

    assert settings.device.startswith("cuda"), f"expected CUDA, got {settings.device}"
    torch.cuda.init()
    run(args)


if __name__ == "__main__":
    main()
