#!/usr/bin/env python3
"""Downloads the seven saved files (optional, 2.1 GB) to the paths the reproduction scripts read.

  python fetch_saved_files.py            download what is missing, check every SHA-256
  python fetch_saved_files.py --check    only check the files already here

The files are attached to the release "saved-files" of this repository. They are three LoRA adapters for
Qwen3.5-4B, two for Qwen3.5-2B and two ridge maps. None is needed to rerun the work: without them the scripts in
o49/reproduce/ train their own adapters. With them, reproduce_main.py and reproduce_transfer.py also print the
comparison with the article's stored figures, fact by fact.

Standard library only. SAVED_FILES.tsv (same folder) gives each file's size and SHA-256.
"""
import csv
import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://github.com/BenjaSchindler/teach-one-read-another/releases/download/saved-files/"

# name of the file in the release  ->  path in this tree
ASSETS = {
    "qwen3.5-4b_verdict_w4_seed0.safetensors": "round11/premise/V-17f/results/q4/adapters/V_w4_f0.safetensors",
    "qwen3.5-4b_verdict_w4_seed1.safetensors": "round11/premise/V-17f/results/q4/adapters/V_w4_f1.safetensors",
    "qwen3.5-4b_scrambled_w4_seed0.safetensors": "round11/premise/V-17f/results/q4/adapters/R_w4_f0.safetensors",
    "qwen3.5-2b_verdict_w4_seed0.safetensors": "round13/premise/V-24/results/q2/adapters/V_w4_f0.safetensors",
    "qwen3.5-2b_verdict_w4_seed1.safetensors": "round13/premise/V-24/results/q2/adapters/V_w4_f1.safetensors",
    "ridge-map_2b-to-4b_layer5_half0.pt": "round13/premise/V-24/results/maps/f_5_5_0.pt",
    "ridge-map_2b-to-4b_layer5_half1.pt": "round13/premise/V-24/results/maps/f_5_5_1.pt",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    only_check = "--check" in sys.argv[1:]
    with open(os.path.join(HERE, "SAVED_FILES.tsv")) as f:
        want = {row["path"]: row for row in csv.DictReader(f, delimiter="\t")}
    bad = 0
    for asset, rel in ASSETS.items():
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            if only_check:
                print(f"missing    {rel}")
                bad += 1
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"download   {asset}  ({int(want[rel]['bytes']) / 1e6:.0f} MB)")
            urllib.request.urlretrieve(BASE + asset, path + ".part")
            os.replace(path + ".part", path)
        if sha256(path) == want[rel]["sha256"]:
            print(f"ok         {rel}")
        else:
            print(f"SHA-256 DIFFERS  {rel}")
            bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
