#!/usr/bin/env python3
"""Text -> SOMA-skeleton BVH with NVIDIA Kimodo, for the SuperMimic GUI.

Runs inside kimodo/.venv. Calls Kimodo's own CLI (kimodo.scripts.generate) with --bvh, then copies the BVH files
into the human-data folder (Data/human_soma_data/kimodo/) next to a small JSON record of the prompt, model and seed,
so each generated clip can be traced back to how it was made.

    kimodo/.venv/bin/python supermimic_gui/tools/kimodo_gen.py --name wave_hello \
        --prompt "A person waves with the right hand." --duration 5 --num-samples 2 \
        --work-dir runs/kimodo/wave_hello --out-dir Data/human_soma_data/kimodo

Kimodo's text encoder is LLM2Vec on meta-llama/Meta-Llama-3-8B-Instruct, a gated Hugging Face model: the account
whose token is used must have accepted the Llama 3 license on its model page. First run downloads ~16 GB.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

LLAMA = "https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct"


def fail(msg, code=2):
    print(f"[KIMODO] ERROR: {msg}", flush=True)
    sys.exit(code)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Output name (file stem)")
    p.add_argument("--prompt", required=True, help="One or more sentences; each sentence is one segment")
    p.add_argument("--duration", default="5", help="Seconds; one value, or one per sentence separated by spaces")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int)
    p.add_argument("--steps", type=int, default=100, help="Diffusion steps")
    p.add_argument("--model", default="kimodo-soma-rp")
    p.add_argument("--work-dir", required=True, help="Kimodo's raw outputs (npz + bvh)")
    p.add_argument("--out-dir", required=True, help="Where the BVH files are copied for retargeting")
    p.add_argument("--text-encoder-cpu", action="store_true", help="Run the 8B text encoder on CPU (<3 GB VRAM)")
    p.add_argument("--no-postprocess", action="store_true", help="Skip Kimodo's foot-skate cleanup")
    a = p.parse_args()

    if "soma" not in a.model:
        fail("Only SOMA models write BVH for SOMA Retargeter (kimodo-soma-rp / kimodo-soma-seed).")
    os.environ.setdefault("TEXT_ENCODER_MODE", "local")  # no probe of a remote text-encoder server
    if a.text_encoder_cpu:
        os.environ["TEXT_ENCODER_DEVICE"] = "cpu"

    from huggingface_hub import get_token
    if not get_token():
        fail("No Hugging Face token. Save one in the GUI (Kimodo tab) or run: kimodo/.venv/bin/hf auth login\n"
             f"         The account must have accepted the Llama 3 license at {LLAMA}")

    work = Path(a.work_dir).resolve()
    out = Path(a.out_dir).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)

    argv = ["kimodo_gen", a.prompt, "--model", a.model, "--duration", str(a.duration),
            "--num_samples", str(a.num_samples), "--diffusion_steps", str(a.steps),
            "--output", str(work / a.name), "--bvh"]
    if a.seed is not None:
        argv += ["--seed", str(a.seed)]
    if a.no_postprocess:
        argv.append("--no-postprocess")
    print("[KIMODO] " + " ".join(argv[1:]), flush=True)

    from kimodo.scripts import generate
    sys.argv = argv
    try:
        generate.main()
    except Exception as exc:  # turn the usual first-run problems into one clear line
        text = f"{type(exc).__name__}: {exc}"
        if "GatedRepo" in text or "401" in text or "403" in text or "gated" in text.lower():
            fail(f"Hugging Face refused the download ({text.splitlines()[0]}).\n"
                 f"         Accept the Llama 3 license with the token's account at {LLAMA} and retry.")
        if "out of memory" in text.lower():
            fail(f"{text.splitlines()[0]}\n         Tick 'text encoder on CPU', or stop training while generating.")
        raise

    bvhs = sorted(work.rglob("*.bvh"))
    if not bvhs:
        fail("Kimodo finished but wrote no BVH file.")
    record = {"generator": "NVIDIA Kimodo", "model": a.model, "prompt": a.prompt, "duration": a.duration,
              "num_samples": a.num_samples, "seed": a.seed, "diffusion_steps": a.steps,
              "postprocess": not a.no_postprocess,
              "created": dt.datetime.now().isoformat(timespec="seconds"),
              "license_note": "Model weights: NVIDIA Open Model License. NVIDIA claims no ownership of outputs."}
    for src in bvhs:
        dst = out / src.name
        shutil.copy2(src, dst)
        dst.with_suffix(".json").write_text(json.dumps({**record, "file": dst.name}, indent=2), encoding="utf-8")
        print(f"[KIMODO] saved {dst}", flush=True)
    print(f"[KIMODO] {len(bvhs)} BVH file(s) ready for retargeting", flush=True)


if __name__ == "__main__":
    main()
