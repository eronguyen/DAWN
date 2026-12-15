"""A frozen DINOv3 image encoder (the image features both modules read): images [B, 3, H, W] in
[-1, 1] -> tokens [B, N, D] (its last hidden state). Preprocessing is the processor's,
done in torch on the images' device: bilinear resize to `size` (a side, or (height, width)),
ImageNet normalisation. ConvNeXt-S at 224 px: N = 50 (the pooled token + a 7 x 7 grid);
at 224 x 448 (the pair layout): N = 99 (+ a 7 x 14 grid). D = 768."""

import torch
from torch import nn
from torch.nn import functional as F

DINO = "facebook/dinov3-convnext-small-pretrain-lvd1689m"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class DinoEncoder(nn.Module):
    def __init__(self, model, size=224):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        config = model.config
        self.dim = config.hidden_sizes[-1] if hasattr(config, "hidden_sizes") else config.hidden_size
        self.size = (int(size), int(size)) if isinstance(size, int) else tuple(int(s) for s in size)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        with torch.no_grad():
            self.num_tokens = int(self(torch.zeros(1, 3, *self.size)).shape[1])

    @classmethod
    def from_pretrained(cls, path=DINO, size=224):
        from transformers import AutoModel

        return cls(AutoModel.from_pretrained(path), size)

    def train(self, mode=True):           # always frozen, always in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        x = (images.float() + 1) / 2
        if tuple(x.shape[-2:]) != self.size:
            x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False,
                              antialias=True)
        x = ((x - self.mean) / self.std).to(self.mean.dtype)
        weight = next(self.model.parameters())
        return self.model(pixel_values=x.to(weight.dtype)).last_hidden_state
