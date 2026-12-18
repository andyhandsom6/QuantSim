"""CUDA implementation of the BGE CLS encoder used for the server rerun."""

from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from torch.nn.functional import normalize
from transformers import BertConfig, BertModel


class BGE:
    def __init__(self, model_dir, dtype="bfloat16"):
        if not torch.cuda.is_available() or (dtype == "bfloat16" and not torch.cuda.is_bf16_supported()):
            raise RuntimeError("This backend requires a CUDA GPU with support for the selected precision")
        model_dir = Path(model_dir)
        self.device = torch.device("cuda")
        self.args = BertConfig.from_json_file(str(model_dir / "config.json"))
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.cls, self.sep, self.pad = (self.tokenizer.token_to_id(token) for token in ("[CLS]", "[SEP]", "[PAD]"))
        if self.args.model_type != "bert" or None in (self.cls, self.sep, self.pad):
            raise ValueError("Expected a BERT BGE checkpoint with CLS/SEP/PAD")
        weights = load_file(str(model_dir / "model.safetensors"))
        weights.pop("embeddings.position_ids", None)
        self.model = self.load(weights, "sdpa")
        self.verify_attention(weights, getattr(torch, dtype))

    def load(self, weights, attention):
        config = BertConfig.from_dict(self.args.to_dict())
        config._attn_implementation = attention
        model = BertModel(config).eval()
        model.load_state_dict(weights, strict=True)
        return model.to(self.device)

    @torch.inference_mode()
    def verify_attention(self, weights, dtype):
        ids = torch.tensor([[self.cls, 1562, self.sep, self.pad],
                            [self.cls, 3079, 3617, self.sep]], device=self.device)
        mask = ids.ne(self.pad)
        eager = self.load(weights, "eager")
        reference = eager(ids, attention_mask=mask).last_hidden_state[:, 0]
        accelerated = self.model(ids, attention_mask=mask).last_hidden_state[:, 0]
        self.max_kernel_difference = (reference - accelerated).abs().max().item()
        if self.max_kernel_difference > 1e-4:
            raise RuntimeError(f"CUDA attention differs from the reference: {self.max_kernel_difference:g}")
        self.model.to(dtype=dtype)
        lowered = self.model(ids, attention_mask=mask).last_hidden_state[:, 0]
        cosines = (normalize(reference.float(), dim=1) * normalize(lowered.float(), dim=1)).sum(dim=1)
        self.max_pooling_cosine_difference = 1 - cosines.min().item()
        if self.max_pooling_cosine_difference > .001:
            raise RuntimeError(f"Low-precision CUDA cosine check failed: {self.max_pooling_cosine_difference:g}")

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    @torch.inference_mode()
    def encode(self, window_ids, width):
        ids = np.full((len(window_ids), width), self.pad, dtype=np.int64)
        mask = np.zeros(ids.shape, dtype=bool)
        for row, segment in enumerate(window_ids):
            length = len(segment) + 2
            if length > width or not segment:
                raise ValueError("Empty segment or segment longer than model batch width")
            ids[row, :length] = [self.cls, *segment, self.sep]
            mask[row, :length] = True
        result = self.model(torch.from_numpy(ids).to(self.device), attention_mask=torch.from_numpy(mask).to(self.device))
        return normalize(result.last_hidden_state[:, 0].float(), dim=1).cpu().numpy()
