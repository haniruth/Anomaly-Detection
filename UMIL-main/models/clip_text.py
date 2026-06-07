"""CLIP text-encoder utilities for semantic anomaly labels.

The latest XD-Violence workflow uses the frozen text tower from the local
X-CLIP/K400 checkpoint to build class prototypes such as ``Fighting`` and
``Shooting``.  FeatureUMIL then learns a small visual projection into this text
space while the CLIP text encoder itself remains frozen.
"""

from pathlib import Path

import torch
from torch import nn

import clip
from clip.model import LayerNorm, Transformer


class CLIPTextEncoder(nn.Module):
    """Text-only CLIP encoder used to build frozen semantic class prototypes."""

    def __init__(self, context_length, vocab_size, transformer_width, transformer_heads, transformer_layers, embed_dim):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, transformer_width))
        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask(),
        )
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

    def build_attention_mask(self):
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    def encode_text(self, text):
        x = self.token_embedding(text)
        eos_index = text.argmax(dim=-1)
        x = x + self.positional_embedding
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        return x[torch.arange(x.shape[0], device=x.device), eos_index] @ self.text_projection


def _state_dict_from_checkpoint(path):
    """Return the model state dict from common checkpoint wrapper formats."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        return checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    return checkpoint


def load_clip_text_encoder(checkpoint_path, device):
    """Load and freeze the CLIP text tower from an X-CLIP/K400 checkpoint."""
    state_dict = _state_dict_from_checkpoint(checkpoint_path)
    required = ["token_embedding.weight", "positional_embedding", "ln_final.weight", "text_projection"]
    missing = [key for key in required if key not in state_dict]
    if missing:
        raise KeyError(f"Checkpoint {checkpoint_path} is missing CLIP text keys: {missing}")

    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size, transformer_width = state_dict["token_embedding.weight"].shape
    embed_dim = state_dict["text_projection"].shape[1]
    # Infer the CLIP text tower shape from the checkpoint so this helper works
    # with the local X-CLIP/K400 checkpoint rather than a separately downloaded
    # CLIP package checkpoint.
    transformer_layers = len(
        {
            key.split(".")[2]
            for key in state_dict
            if key.startswith("transformer.resblocks.") and key.endswith(".attn.in_proj_weight")
        }
    )
    transformer_heads = transformer_width // 64

    model = CLIPTextEncoder(
        context_length=context_length,
        vocab_size=vocab_size,
        transformer_width=transformer_width,
        transformer_heads=transformer_heads,
        transformer_layers=transformer_layers,
        embed_dim=embed_dim,
    )
    text_state = {key: value for key, value in state_dict.items() if key in model.state_dict()}
    model.load_state_dict(text_state, strict=True)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


@torch.no_grad()
def build_text_embeddings(checkpoint_path, class_names, device, prompt_template="a video of {}"):
    """Encode semantic class names into normalized CLIP text prototypes."""
    checkpoint_path = Path(checkpoint_path)
    prompts = [prompt_template.format(name.lower()) for name in class_names]
    text_tokens = clip.tokenize(prompts, context_length=77).to(device)
    text_encoder = load_clip_text_encoder(checkpoint_path, device)
    embeddings = text_encoder.encode_text(text_tokens).float()
    # Keep class prototypes normalized; FeatureUMIL learns a visual projection
    # that is compared to these fixed text embeddings.
    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    del text_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embeddings
