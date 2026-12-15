"""Local, symmetric chunk alignment with the Chinese BGE encoder."""

import hashlib
import json
import os
import time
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


def windows(ids, max_tokens, max_windows):
    """Partition every token, with optional evenly spaced window centers."""
    if not ids:
        raise ValueError("The normalized report produced zero tokens")
    size = len(ids)
    count = (size + max_tokens - 1) // max_tokens
    if max_windows and count > max_windows:
        centers = ((2 * i + 1) * count // (2 * max_windows) for i in range(max_windows))
    else:
        centers = range(count)
    spans = [(k * size // count, (k + 1) * size // count) for k in centers]
    return [ids[start:end] for start, end in spans], spans, count


def cache_key(doc, encoder_signature, chunk_tokens, max_windows):
    key = f"{doc.code}:{doc.year}:{doc.clean_sha256}:{encoder_signature}:{chunk_tokens}:{max_windows}"
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def collect(model, docs, cache_dir, encoder_signature, chunk_tokens, max_windows, batch_size):
    """Encode each company-year once and checkpoint batches of documents."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    missing = []
    for doc in docs:
        key = (doc.code, doc.year)
        path = cache_dir / (cache_key(doc, encoder_signature, chunk_tokens, max_windows) + ".npz")
        if path.exists():
            with np.load(path) as entry:
                outputs[key] = (entry["vectors"], entry["spans"], int(entry["total"]), int(entry["all_chunks"]))
        else:
            missing.append((doc, key, path))
    started = time.monotonic()
    print(f"BGE input {len(docs)} documents, {len(outputs)} cached, {len(missing)} to encode", flush=True)
    for start in range(0, len(missing), 16):
        group = missing[start:start + 16]
        specs = []
        combined = []
        for doc, key, path in group:
            ids = model.tokenize(doc.text)
            chunks, spans, all_chunks = windows(ids, chunk_tokens, max_windows)
            specs.append((key, path, len(combined), len(chunks), np.asarray(spans, dtype=np.int32), len(ids), all_chunks))
            combined.extend(chunks)
        batches = [model.encode(combined[i:i + batch_size], chunk_tokens + 2)
                   for i in range(0, len(combined), batch_size)]
        vectors = np.concatenate(batches)
        for key, path, offset, count, spans, tokens, all_chunks in specs:
            data = vectors[offset:offset + count]
            if not np.isfinite(data).all() or not np.allclose(np.linalg.norm(data, axis=1), 1, atol=1e-4):
                raise ValueError(f"Invalid embedding for {key}")
            stage = path.with_suffix(".tmp")
            with stage.open("wb") as out:
                np.savez(out, vectors=data, spans=spans, total=tokens, all_chunks=all_chunks)
            os.replace(stage, path)
            outputs[key] = (data, spans, tokens, all_chunks)
        if start % 128 == 0 or start + len(group) == len(missing):
            print(f"BGE completed {start + len(group)}/{len(missing)} uncached documents in {time.monotonic() - started:.1f}s", flush=True)
    return outputs


def compare(previous, current, detail=False):
    """Average each window's closest cosine in both directions."""
    left, left_spans, _, _ = previous
    right, right_spans, _, _ = current
    # Use both directions, with equal year weights even for different document lengths.
    dots = np.clip(left @ right.T, 0.0, 1.0)
    p_max = dots.max(axis=1)
    c_max = dots.max(axis=0)
    left_score = float(np.mean(p_max, dtype=np.float64))
    right_score = float(np.mean(c_max, dtype=np.float64))
    aggregate = .5 * (left_score + right_score), left_score, right_score
    if not detail:
        return aggregate
    p_match = dots.argmax(axis=1)
    c_match = dots.argmax(axis=0)
    def matches(spans, indices, values):
        return [[int(a), int(b), int(i), round(float(v), 8)]
                for (a, b), i, v in zip(spans, indices, values)]
    return (*aggregate, int(c_max.argmin()), matches(left_spans, p_match, p_max), matches(right_spans, c_match, c_max))


def encode_short(model, text, chunk_tokens):
    ids = model.tokenize(text)
    chunks, spans, count = windows(ids, chunk_tokens, 0)
    vectors = model.encode(chunks, max(map(len, chunks)) + 2)
    return vectors, np.asarray(spans), len(ids), count
