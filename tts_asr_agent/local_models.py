"""CLI adapters for local text planning and independent English ASR."""

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    planner = modes.add_parser("plan")
    planner.add_argument("--model", required=True, help="Local Transformers checkpoint")
    asr = modes.add_parser("asr")
    asr.add_argument("--model", required=True, help="Local faster-whisper checkpoint")
    asr.add_argument("audio")
    args = parser.parse_args()
    checkpoint = str(Path(args.model).expanduser())

    if args.mode == "plan":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32,
        ).eval()
        messages = json.load(sys.stdin)["messages"]
        tokens = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )
        with torch.inference_mode():
            output = model.generate(**tokens, max_new_tokens=256, do_sample=False)
        print(tokenizer.decode(output[0, tokens["input_ids"].shape[-1]:], skip_special_tokens=True))
    else:
        from faster_whisper import WhisperModel

        model = WhisperModel(checkpoint, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
        segments, _ = model.transcribe(args.audio, language="en", beam_size=5)
        print(" ".join(segment.text.strip() for segment in segments))


if __name__ == "__main__":
    main()
