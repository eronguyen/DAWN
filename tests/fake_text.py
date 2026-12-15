"""A stand-in CLIP text cache (dawn/models/encoder/clip.py layout): instruction i -> states
filled with i."""

import numpy as np

from dawn.models.encoder.clip import text_key


def write_cache(cache, strings, shape=(77, 768), length=4):
    cache.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(sorted(strings)):
        np.savez(cache / f"{text_key(text)}.npz", hidden_states=np.full(shape, float(i), np.float32),
                 attention_mask=np.arange(shape[0]) < length)
    return cache
