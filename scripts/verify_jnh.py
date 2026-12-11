"""diffusers-ui-jnh — low-host-RAM int8 load verification on a live CUDA rig.

Proves the jnh mode end-to-end on exactly the class of box that killed the
mxv.3 first attempt (16 GB VRAM + ~15 GB host RAM): with the explicit
device-type map ``device_map="cuda"`` beside the granular torchao config,
Z-Image-Turbo int8 must

  1. load without the OOM killer firing — host RSS peak (VmHWM) stays far
     below the ~23 GiB full-bf16 materialization of the no-map path,
  2. land fully CUDA-resident as torchao int8 tensors (residency census +
     a sampled quantized-tensor type; no meta/cpu components),
  3. generate one 1024x1024 turbo image (9 steps, CFG 0.0),
  4. unload cleanly and reload (the reload is what mxv.3 never reached).

SHARED-GPU NOTE: another user may start consuming VRAM while this runs.
Unlike verify_mxv3.py this harness does NOT refuse a squatter — torch.cuda
counters are process-scoped so our numbers stay valid; instead it records
foreign compute-apps (pids + MiB) before and after every phase, requires
enough FREE VRAM at each phase start (default gate: 13 GiB), and on a CUDA
OOM classifies the failure by comparing the foreign footprint: a grower =>
ENVIRONMENTAL (re-run), no grower => real.

Usage (on the CUDA rig, from the repo root):

    .venv/bin/python scripts/verify_jnh.py                 # auto mode (rig trips it)
    .venv/bin/python scripts/verify_jnh.py --mode on       # force low-RAM mode
    .venv/bin/python scripts/verify_jnh.py --skip-reload

Writes /root/jnh_results.json.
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

# Recover headroom at multi-GB working sets (EveryDream2trainer/doc/QLORA_VRAM.md);
# must be set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from backend.config import settings  # noqa: E402
from backend.domain import ModelEntry  # noqa: E402
from backend.model_registry import loader as loader_module  # noqa: E402
from backend.model_registry.loader import PipelineLoader  # noqa: E402
from backend.pipeline.capabilities import (  # noqa: E402
    capabilities_for,
    pipeline_call_extras,
)

GIB = 2**30
SOURCE = "Tongyi-MAI/Z-Image-Turbo"
BASE = "zimage"


def vm_hwm_gib() -> float:
    """Peak resident set of THIS process — the host-RAM scoreboard for jnh."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 2**20
    return float("nan")


def foreign_compute_apps() -> list[str]:
    """Other users' compute processes on the GPU (pid + MiB). Empty = we're alone."""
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


def free_vram_gib() -> float:
    used = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip()
    total = torch.cuda.get_device_properties(0).total_memory / GIB
    return total - float(used) / 2**10


def snapshot() -> dict[str, float]:
    return {
        "alloc": round(torch.cuda.memory_allocated() / GIB, 2),
        "peak_alloc": round(torch.cuda.max_memory_allocated() / GIB, 2),
        "reserved": round(torch.cuda.memory_reserved() / GIB, 2),
        "peak_reserved": round(torch.cuda.max_memory_reserved() / GIB, 2),
        "vm_hwm_gib": round(vm_hwm_gib(), 2),
    }


def log(label: str, snap: dict) -> None:
    print(f"  {label:<26} alloc={snap['alloc']:>6.2f}  peak_alloc={snap['peak_alloc']:>6.2f}  "
          f"reserved={snap['reserved']:>6.2f}  peak_reserved={snap['peak_reserved']:>6.2f}  "
          f"host_vm_hwm={snap['vm_hwm_gib']:>6.2f} GiB")


def census(pipe) -> dict[str, str]:
    """Per component: param devices, accelerate hooks, sample param tensor
    classes — proves CUDA-resident torchao int8, not meta/CPU offload."""
    out: dict[str, str] = {}
    for name in ("transformer", "text_encoder", "vae"):
        comp = getattr(pipe, name, None)
        if comp is None:
            out[name] = "missing"
            continue
        devices: dict[str, int] = {}
        types: dict[str, int] = {}
        hooked = 0
        for _, p in comp.named_parameters():
            devices[str(p.device)] = devices.get(str(p.device), 0) + 1
            t = type(p).__name__
            types[t] = types.get(t, 0) + 1
        for m in comp.modules():
            if getattr(m, "_hf_hook", None) is not None:
                hooked += 1
        out[name] = (f"devices={devices}, accel_hooks={hooked}, "
                     f"tensor_types={dict(sorted(types.items(), key=lambda kv: -kv[1])[:3])}")
    return out


def make_entry() -> ModelEntry:
    return ModelEntry(
        key=f"jnh-{uuid.uuid4().hex[:8]}",
        name="Z-Image-Turbo int8 low-RAM (jnh verify)",
        base=BASE, source=SOURCE, source_type="hf_repo_id",
        quantization="int8", vae_tiling=True, use_compel=False,
    )


def generate(pipe, args) -> tuple[object, float]:
    caps = capabilities_for(BASE)
    step = caps.resolution_step
    w = h = max(256, round(args.size / step) * step)
    gen = torch.Generator(device=settings.seed_device).manual_seed(args.seed)
    kwargs = dict(
        prompt=args.prompt, negative_prompt="", width=w, height=h,
        num_inference_steps=args.steps, generator=gen, guidance_scale=args.cfg,
    )
    kwargs.update(pipeline_call_extras(BASE))
    t0 = time.perf_counter()
    result = pipe(**kwargs)
    return result, time.perf_counter() - t0


def gate_phase_start(tag: str, min_free_gib: float) -> list[str]:
    """Shared-rig courtesy: log squatters, refuse to start a phase if their
    footprint would make a real OOM indistinguishable from headroom failure."""
    foreign = foreign_compute_apps()
    free = free_vram_gib()
    print(f"  [{tag}] free VRAM {free:.2f} GiB | other compute apps: "
          f"{foreign if foreign else 'none'}")
    if free < min_free_gib:
        print(f"  !! {free:.2f} GiB free < {min_free_gib} GiB gate — another user "
              f"is eating the card; aborting cleanly (results so far are kept). "
              f"Re-run when the GPU has headroom.")
        sys.exit(3)
    return foreign


def classify_oom(tag: str, before: list[str], exc: Exception) -> None:
    after = foreign_compute_apps()
    print(f"  !! CUDA error during {tag}: {exc}")
    print(f"  !! foreign apps before={before or '[]'} after={after or '[]'}")
    if after and after != before:
        print("  => ENVIRONMENTAL: a foreign process grew while we ran. Not a "
              "code failure — re-run when the card is quieter.")
    else:
        print("  => no foreign growth; this OOM is a real headroom problem — "
              "investigate the numbers above.")
    sys.exit(4)


def drop_page_caches() -> None:
    """Keep inter-phase MemAvailable/VmHWM readings comparable — safetensors
    mmap pages are reclaimable but count toward RSS (diffusers-ui-jnh run
    note: reload-phase MemAvailable dipped to 3.7 GiB mostly as page cache)."""
    if Path("/proc/sys/vm/drop_caches").exists():
        try:
            subprocess.run("sync && echo 3 > /proc/sys/vm/drop_caches",
                           shell=True, check=True, timeout=120)
            print("  page cache dropped")
        except Exception as exc:
            print(f"  !! drop_caches failed (non-fatal): {exc}")


def run_phase(loader: PipelineLoader, tag: str, args, rows: list) -> None:
    print(f"\n== phase: {tag} ==")
    drop_page_caches()
    before = gate_phase_start(tag, args.min_free_gib)
    row: dict = {"phase": tag, "foreign_before": before}

    mem_min_during_load = [float("inf")]

    def poll():  # coarse MemAvailable sampler around the load
        avail = loader_module._mem_available_gib()
        if avail is not None:
            mem_min_during_load[0] = min(mem_min_during_load[0], avail)

    t0 = time.perf_counter()
    try:
        poll()
        pipe = loader.load(make_entry())
        poll()
    except Exception as exc:
        if "CUDA" in str(exc) or "out of memory" in str(exc).lower():
            classify_oom(f"load ({tag})", before, exc)
        raise
    row["load_s"] = round(time.perf_counter() - t0, 1)
    torch.cuda.reset_peak_memory_stats()
    row["after_load"] = snapshot()
    row["mem_available_min_during_load"] = round(mem_min_during_load[0], 2)
    log(f"after load ({row['load_s']}s)", row["after_load"])
    if row["after_load"]["vm_hwm_gib"] > args.host_ram_fail_gib:
        print(f"  !! host VmHWM {row['after_load']['vm_hwm_gib']:.2f} GiB exceeds "
              f"{args.host_ram_fail_gib} GiB — host RAM was NOT bound near one "
              f"shard (expect ~largest-shard + ~3 GiB, incl. reclaimable mmap)")
    row["residency"] = census(pipe)
    # The real torchao-only criterion: no bitsandbytes tensor subclasses on any
    # component. ("bitsandbytes" in sys.modules is useless — diffusers' own
    # `from diffusers.quantizers import PipelineQuantizationConfig` imports it
    # unconditionally, verified on the rig, diffusers-ui-jnh run note.)
    row["bnb_tensors"] = sum(
        1
        for name in ("transformer", "text_encoder", "vae")
        for _, p in getattr(pipe, name).named_parameters()
        if type(p).__module__.split(".")[0] == "bitsandbytes"
    )
    print(f"  bitsandbytes quantized tensors across components: {row['bnb_tensors']}")
    for comp, c in row["residency"].items():
        print(f"  resident[{comp}]: {c}")
        if "cpu" in c or "meta" in c:
            print("  !! NOT fully CUDA-resident — invalid result (QLORA_VRAM.md §3)")

    try:
        result, secs = generate(pipe, args)
    except Exception as exc:
        classify_oom(f"generate ({tag})", before, exc)
        raise
    row["gen_s"] = round(secs, 1)
    row["after_generate"] = snapshot()
    log(f"after generate ({row['gen_s']}s)", row["after_generate"])
    out = Path(f"/root/jnh_{tag.replace(' ', '_')}.png")
    result.images[0].save(out)
    print(f"  image saved: {out}")
    del result, pipe

    loader.unload()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    row["after_unload"] = snapshot()
    log("after unload", row["after_unload"])
    rows.append(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="auto", choices=["auto", "on", "off"],
                    help="settings.low_ram_int8_load value for the run (default auto: "
                         "on this 15 GiB-RAM box the heuristic must trip low-RAM mode)")
    ap.add_argument("--prompt", default="a red fox sitting on a park bench, golden hour photograph")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--min-free-gib", type=float, default=13.0)
    ap.add_argument("--host-ram-fail-gib", type=float, default=13.5,
                    help="VmHWM above this after load => meta dispatch failed "
                         "(bound includes file-backed mmap pages; the no-map "
                         "path died at ~23 GiB anonymous on the 15 GiB-RAM box)")
    ap.add_argument("--skip-reload", action="store_true")
    args = ap.parse_args()

    assert settings.device.startswith("cuda"), f"expected CUDA, got {settings.device}"
    settings.low_ram_int8_load = args.mode
    torch.cuda.init()
    free0 = free_vram_gib()
    print(f"device: {torch.cuda.get_device_name(0)} | "
          f"total: {torch.cuda.get_device_properties(0).total_memory / GIB:.2f} GiB | "
          f"free now: {free0:.2f} GiB | mode: {args.mode}")
    avail = loader_module._mem_available_gib()
    decided = loader_module._use_low_ram_int8_device_map()
    print(f"host MemAvailable: {avail and round(avail, 1)} GiB | "
          f"low-RAM device_map decision: {decided}")
    if args.mode == "auto" and not decided:
        print("  !! auto mode did NOT trip on this box — MemAvailable "
              f"{avail:.1f} GiB >= {loader_module._LOW_RAM_INT8_MEM_AVAILABLE_GIB} GiB")
    # (page cache is dropped per phase inside run_phase)
    baseline = snapshot()
    log("baseline (pre-load)", baseline)
    loader = PipelineLoader()
    rows: list = []
    run_phase(loader, "load gen int8 low-RAM", args, rows)
    if not args.skip_reload:
        run_phase(loader, "reload after unload", args, rows)

    bnb_mod = "bitsandbytes" in sys.modules
    bnb_tensors = sum(r["bnb_tensors"] for r in rows)
    print(f"\nbitsandbytes imported during run: {bnb_mod} (diffusers' own "
          f"quantizer module imports it — expected; USAGE is the criterion)")
    print(f"bitsandbytes quantized tensors used by the int8 loads: {bnb_tensors} (must be 0)")
    print("\n== summary ==")
    for r in rows:
        print(f"{r['phase']:<28} vm_hwm={r['after_load']['vm_hwm_gib']:>6.2f}  "
              f"peak_reserved={r['after_generate']['peak_reserved']:>6.2f}  "
              f"gen_s={r['gen_s']:>5.1f}")
    worst = max(r["after_generate"]["peak_reserved"] for r in rows)
    hwm = max(r["after_load"]["vm_hwm_gib"] for r in rows)
    print(f"\nworst peak reserved: {worst:.2f} GiB (gate <15.5) | "
          f"host VmHWM: {hwm:.2f} GiB (no-map path was ~23+ anonymous; note "
          f"VmHWM includes reclaimable safetensors mmap pages) | "
          f"bnb tensors: {bnb_tensors} => "
          f"{'PASS' if worst < 15.5 and hwm <= args.host_ram_fail_gib and bnb_tensors == 0 else 'CHECK NUMBERS'}")
    Path("/root/jnh_results.json").write_text(json.dumps(
        {"mode": args.mode, "baseline": baseline, "rows": rows,
         "bnb_imported": bnb_mod, "bnb_tensors": bnb_tensors}, indent=2))
    print("raw results: /root/jnh_results.json")


if __name__ == "__main__":
    main()
