"""BGE encoder selection and symmetric chunk alignment."""

import hashlib
import os
import sys
import time

import numpy as np

from corpus import encoder_signature as mlx_encoder_signature

if sys.platform == "darwin":
    from semantic_mlx import BGE

    BACKEND = "mlx"
    BACKEND_PACKAGES = ("mlx", "mlx-embeddings")
else:
    from semantic_torch import BGE

    BACKEND = "torch"
    BACKEND_PACKAGES = ("torch", "transformers", "safetensors")


def encoder_signature(model_dir, dtype):
    signature = mlx_encoder_signature(model_dir, dtype)
    if BACKEND == "torch":
        return hashlib.sha256(f"bert_cls_torch_cuda_sdpa_v1:{signature}".encode()).hexdigest()
    return signature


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
