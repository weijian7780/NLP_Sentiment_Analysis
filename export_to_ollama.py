"""Load the fine-tuned model into Ollama, so the app and the evaluation can use it.

    1. Merge the trained LoRA layers into the original Qwen2.5 1.5B.
    2. Convert the result to GGUF, the file format Ollama reads.
    3. Compress it to 4-bit (Q4_K_M), the same as qwen2.5:1.5b in Ollama.
    4. Add it to Ollama under its own name, with the same chat format as qwen2.5:1.5b.

Run it with the fine-tuning environment, with Ollama open and qwen2.5:1.5b downloaded:

    python export_to_ollama.py

It needs llama.cpp (https://github.com/ggml-org/llama.cpp, release b13494) in one folder:
the Windows program files in "bin" and the source code in "src".
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_ollama import HERE, call
from finetune_qlora import MODEL, REVISION

ORIGINAL = "qwen2.5:1.5b"


def run(*command, cwd=None, env=None):
    """Run a program and stop if it fails."""
    result = subprocess.run([str(part) for part in command], cwd=cwd, env=env, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise SystemExit(f"{command[0]} failed:\n{(result.stdout + result.stderr)[-2000:]}")


def newest_run():
    """The most recent fine-tuning run that saved an adapter."""
    runs = sorted(path.parent for path in (HERE / "finetuned").glob("*/adapter"))
    if not runs:
        raise SystemExit("No fine-tuned model found. Run finetune_qlora.py first.")
    return runs[-1]


def main():
    parser = argparse.ArgumentParser(description="Load the fine-tuned model into Ollama.")
    parser.add_argument("--run", type=Path, help="fine-tuning folder (default: the newest one)")
    parser.add_argument("--llama-cpp", type=Path, default=Path.home() / "nlp_llama_cpp")
    parser.add_argument("--name", default="qwen2.5-nusax:1.5b", help="name of the model in Ollama")
    args = parser.parse_args()
    source = args.run or newest_run()
    converter = args.llama_cpp / "src" / "convert_hf_to_gguf.py"
    quantizer = next((args.llama_cpp / "bin").rglob("llama-quantize.exe"), None)
    if not converter.exists() or quantizer is None:
        raise SystemExit(f"llama.cpp is not complete in {args.llama_cpp}")
    original = call("/api/show", {"model": ORIGINAL})  # also checks that Ollama is open

    output = args.llama_cpp / "models" / source.name
    merged, full = output / "merged", output / "full.gguf"
    final = output / "qwen2.5-nusax-1.5b-q4_k_m.gguf"
    output.mkdir(parents=True, exist_ok=True)

    print(f"1/4 Merging {source.name} into {MODEL}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cpu")
    PeftModel.from_pretrained(model, source / "adapter").merge_and_unload().save_pretrained(merged)
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained(merged)
    del model

    print("2/4 Converting to GGUF", flush=True)
    # The converter loads the sentencepiece library even for models like Qwen that do not
    # use it. An empty stand-in is enough, so it does not have to be installed.
    stand_in = output / "stand_in"
    stand_in.mkdir(exist_ok=True)
    (stand_in / "sentencepiece.py").write_text("class SentencePieceProcessor:\n    pass\n", encoding="utf-8")
    run(sys.executable, "-B", converter, merged, "--outfile", full, "--outtype", "bf16",
        env={**os.environ, "PYTHONPATH": str(stand_in)})

    print("3/4 Compressing to Q4_K_M", flush=True)
    run(quantizer, full, final, "Q4_K_M")

    print(f"4/4 Adding {args.name} to Ollama", flush=True)
    modelfile = output / "Modelfile"
    modelfile.write_text(f'FROM ./{final.name}\nTEMPLATE """{original["template"]}"""\n'
                         f'SYSTEM """{original["system"]}"""\n', encoding="utf-8", newline="\n")
    run("ollama", "create", args.name, "-f", modelfile, cwd=output)

    # Only the final file is needed, so remove the in-between versions.
    shutil.rmtree(merged)
    shutil.rmtree(stand_in)
    full.unlink()
    made = call("/api/show", {"model": args.name})
    print(f"Done: {args.name} | {made['details']['quantization_level']} | {final.stat().st_size / 1e6:.0f} MB | "
          f"same chat format as {ORIGINAL}: "
          f"{made['template'] == original['template'] and made['system'] == original['system']}\n"
          f"Files to share with teammates (GGUF and Modelfile): {output}")


if __name__ == "__main__":
    main()
