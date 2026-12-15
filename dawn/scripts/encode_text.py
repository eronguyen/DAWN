"""Build the CLIP text cache of every instruction a play folder can produce.

    python -m dawn.scripts.encode_text --data data/calvin_play_v2   # -> <data>/text_cache_clip
    python -m dawn.scripts.encode_text --data data/droid_play_v2

Instructions: the training and evaluation phrases (annotations.json), the labels (labels.npz
of the folder and of its splits, e.g. validation/) and "" (unlabelled frames). Entries that
exist are kept, so it is safe to run again.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dawn.models.encoder.clip import CACHE_NAME, CLIP, encode_instructions


def collect_instructions(data):
    root, strings = Path(data), {""}
    annotations = root / "annotations.json"
    if annotations.exists():
        phrases = json.loads(annotations.read_text())
        for phrase_list in phrases.get("train", {}).values():
            strings.update(phrase_list)
        strings.update(phrases.get("eval", {}).values())
    for labels in (root / "labels.npz", *root.glob("*/labels.npz")):
        if labels.exists():
            with np.load(labels, allow_pickle=False) as table:
                strings.update(str(x) for x in table["lang"])
    return sorted(strings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/calvin_play_v2"))
    parser.add_argument("--out", type=Path, default=None, help=f"default: <data>/{CACHE_NAME}")
    parser.add_argument("--clip", default=CLIP)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    strings = collect_instructions(args.data)
    out = args.out or args.data / CACHE_NAME
    print(f"{len(strings)} instructions -> {out}", flush=True)
    encode_instructions(strings, out, args.clip, args.device)


if __name__ == "__main__":
    main()
