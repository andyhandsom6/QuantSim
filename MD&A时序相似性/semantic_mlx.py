"""Apple MLX implementation of the original local BGE encoder."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_embeddings.models import bert
from tokenizers import Tokenizer


class FusedAttention(bert.BertSelfAttention):
    def __call__(self, hidden_states, attention_mask=None):
        q = self.transpose_for_scores(self.query(hidden_states))
        k = self.transpose_for_scores(self.key(hidden_states))
        v = self.transpose_for_scores(self.value(hidden_states))
        result = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.attention_head_size ** -0.5, mask=attention_mask
        )
        return result.transpose(0, 2, 1, 3).reshape(hidden_states.shape)


class BGE:
    def __init__(self, model_dir, dtype="bfloat16"):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        config = json.loads((model_dir / "config.json").read_text())
        self.args = bert.ModelArgs.from_dict(config)
        self.cls = self.tokenizer.token_to_id("[CLS]")
        self.sep = self.tokenizer.token_to_id("[SEP]")
        self.pad = self.tokenizer.token_to_id("[PAD]")
        if self.args.model_type != "bert" or None in (self.cls, self.sep, self.pad):
            raise ValueError("Expected a BERT BGE checkpoint with CLS/SEP/PAD")
        self.dtype = getattr(mx, dtype)
        self.model = bert.Model(self.args)
        weights = self.model.sanitize(mx.load(str(model_dir / "model.safetensors")))
        self.model.load_weights(list(weights.items()), strict=True)
        self.model.eval()
        self.verify_fused_attention()
        mx.eval(self.model.parameters())

    def verify_fused_attention(self):
        """Check the fused kernel against the package's unfused fp32 BERT."""
        ids = mx.array([[self.cls, 1562, self.sep, self.pad],
                        [self.cls, 3079, 3617, self.sep]], dtype=mx.int32)
        mask = (ids != self.pad).astype(mx.float32)
        reference = self.model(ids, attention_mask=mask).last_hidden_state[:, 0]
        mx.eval(reference)
        for layer in self.model.encoder.layer:
            previous = layer.attention.self
            fused = FusedAttention(self.args)
            fused.update(previous.parameters())
            layer.attention.self = fused
        accelerated = self.cls_embeddings(ids, mask)
        error = float(mx.max(mx.abs(reference - accelerated)).item())
        if error > 1e-4:
            raise RuntimeError(f"Fused attention disagrees with reference: {error:g}")
        self.max_kernel_difference = error
        self.model.set_dtype(self.dtype)
        lowered = self.cls_embeddings(ids, mask)
        difference = 1 - float(mx.min(mx.sum(self.unit_rows(reference) * self.unit_rows(lowered), axis=1)).item())
        if difference > .001:
            raise RuntimeError(f"Low-precision cosine check failed: {difference:g}")
        self.max_pooling_cosine_difference = difference

    @staticmethod
    def unit_rows(features):
        features = features.astype(mx.float32)
        return features / mx.linalg.norm(features, axis=1, keepdims=True)

    def cls_embeddings(self, ids, mask):
        hidden = self.model.embeddings(ids)
        extent = self.model.get_extended_attention_mask(mask).astype(hidden.dtype)
        return self.model.encoder(hidden, extent)[:, 0]

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode(self, window_ids, width):
        batch = len(window_ids)
        ids = np.full((batch, width), self.pad, dtype=np.int32)
        mask = np.zeros((batch, width), dtype=np.float32)
        for i, segment in enumerate(window_ids):
            length = len(segment) + 2
            if length > width or not segment:
                raise ValueError("Empty segment or segment longer than model batch width")
            ids[i, 0] = self.cls
            ids[i, 1:length - 1] = segment
            ids[i, length - 1] = self.sep
            mask[i, :length] = 1
        features = self.cls_embeddings(mx.array(ids), mx.array(mask))
        return np.array(self.unit_rows(features))
