"""Publish the fine-tuned Model B to the Hugging Face Hub.

Usage:
  huggingface-cli login            # or: export HF_TOKEN=hf_xxx   (token needs *write* access)
  python upload_to_hub.py --repo-id YOUR_USERNAME/mms-tts-khm-finetuned [--private]
        [--folder models/mms-tts-khm-finetuned] [--dataset-id ORG/DATASET] [--dry-run]
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

CARD = """---
license: cc-by-nc-4.0
language:
- km
library_name: transformers
pipeline_tag: text-to-speech
base_model: facebook/mms-tts-khm
tags:
- text-to-speech
- khmer
- vits
- mms
---

# {name}

Khmer text-to-speech: `facebook/mms-tts-khm` (VITS, 16 kHz) fine-tuned on the DDD Cambodia Khmer Speech Dataset{dataset_line}.

## Usage
```python
import torch, scipy.io.wavfile as wavfile
from transformers import VitsModel, VitsTokenizer

repo = "{repo_id}"
tokenizer = VitsTokenizer.from_pretrained(repo)
model = VitsModel.from_pretrained(repo).eval()

inputs = tokenizer("សួស្តី សូមស្វាគមន៍មកកាន់ប្រទេសកម្ពុជា", return_tensors="pt")
torch.manual_seed(42)
with torch.no_grad():
    wav = model(**inputs).waveform[0].numpy()
wavfile.write("out.wav", model.config.sampling_rate, wav)
```

## Training details
- Base model: `facebook/mms-tts-khm`
- Training code: [ylacombe/finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits)
- Epochs / batch size / learning rate: TODO (fill in from your run)
- Data: TODO (hours of audio, speaker count, filtering: 0.5-15 s clips, Khmer text normalized to the tokenizer vocabulary)

## Evaluation
TODO: add your A/B results (e.g. MCD vs. the original model on held-out clips) and audio samples.

## License and limitations
The base model is released under CC-BY-NC 4.0, so this derivative is non-commercial. Check the licence of the training dataset before publishing and adjust if needed.
Characters outside the tokenizer vocabulary (e.g. digits, Latin letters) are dropped, so normalize numbers to Khmer words before synthesis.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="e.g. your-username/mms-tts-khm-finetuned")
    ap.add_argument("--folder", default="models/mms-tts-khm-finetuned")
    ap.add_argument("--dataset-id", default=None, help="Hub ID of the training dataset (for the model card)")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only list the files that would be uploaded")
    args = ap.parse_args()

    folder = Path(args.folder)
    if not (folder / "config.json").exists():
        raise SystemExit(f"{folder} has no config.json. Run the notebook's fine-tuning cell first.")
    if not any((folder / f).exists() for f in ("model.safetensors", "pytorch_model.bin")):
        raise SystemExit(f"No weights found in {folder}.")

    readme = folder / "README.md"
    if not readme.exists():
        dataset_line = f" (`{args.dataset_id}`)" if args.dataset_id else ""
        readme.write_text(CARD.format(name=args.repo_id.split("/")[-1], repo_id=args.repo_id,
                                      dataset_line=dataset_line), encoding="utf-8")
        print("Wrote model card:", readme, "(edit the TODO sections before sharing)")

    ignore = ["checkpoint-*", "optimizer*", "*.pt", "*.pth", "runs/*", "__pycache__/*", "*.bin.index.json"]
    files = [p.relative_to(folder) for p in sorted(folder.rglob("*")) if p.is_file()]
    print("Files in folder:")
    for f in files:
        print(f"  {f}  ({(folder / f).stat().st_size / 1e6:.1f} MB)")
    if args.dry_run:
        return

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=args.repo_id, repo_type="model",
                      ignore_patterns=ignore, commit_message="Upload fine-tuned mms-tts-khm (VITS)")
    print(f"Done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
