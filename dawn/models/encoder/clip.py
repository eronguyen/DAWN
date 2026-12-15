"""The text encoder (Stable Diffusion 1.5's: CLIP ViT-L/14, last hidden state, 77 tokens) and
its on-disk cache: one file per instruction, `<data>/text_cache_clip/<text_key>.npz` with
hidden_states [77, 768] and attention_mask [77]. As in SD, every token (padding included) is
used; the mask is kept for completeness."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

TEXT_LEN, TEXT_DIM = 77, 768
CLIP = "openai/clip-vit-large-patch14"
CACHE_NAME = "text_cache_clip"

# Cache files are named by the hash of this prompt around the instruction. No encoder sees
# it, but existing caches use these names, so it stays.
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def text_key(instruction):
    return hashlib.sha256(PROMPT.format(task=instruction).encode()).hexdigest()


class ClipEncoder:
    def __init__(self, path=CLIP, device="cuda"):
        from transformers import CLIPTextModel, CLIPTokenizer

        self.tokenizer = CLIPTokenizer.from_pretrained(path)
        self.model = CLIPTextModel.from_pretrained(path).eval().to(device)
        self.device = torch.device(device)

    @torch.inference_mode()
    def __call__(self, instruction):
        """-> (hidden [TEXT_LEN, 768] float32 on the encoder device, mask [TEXT_LEN] bool)."""
        tokens = self.tokenizer([instruction.strip()], max_length=TEXT_LEN, padding="max_length",
                                truncation=True, return_tensors="pt").to(self.device)
        hidden = self.model(tokens.input_ids, attention_mask=tokens.attention_mask)[0]
        return hidden[0].float(), tokens.attention_mask[0].bool()


def encode_instructions(instructions, cache, path=CLIP, device="cuda"):
    """Write the cache entry of every instruction that has none yet (the encoder is built
    only if something is missing)."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    pending = [s for s in sorted(set(instructions)) if not (cache / f"{text_key(s)}.npz").exists()]
    if not pending:
        return
    encoder = ClipEncoder(path, device)
    for done, instruction in enumerate(pending, 1):
        hidden, mask = encoder(instruction)
        temporary = cache / f"{text_key(instruction)}.partial.npz"
        np.savez(temporary, hidden_states=hidden.cpu().numpy(), attention_mask=mask.cpu().numpy())
        os.replace(temporary, cache / f"{text_key(instruction)}.npz")
        if done % 100 == 0 or done == len(pending):
            print(f"TEXT {done}/{len(pending)}", flush=True)
