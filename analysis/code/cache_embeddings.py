"""Optional precompute command. The main runner can also build this cache."""

import argparse
from pathlib import Path

from sample import load_database
from semantic import BGE, collect, encoder_signature


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--database", type=Path, required=True)
    args.add_argument("--layout-database", type=Path)
    args.add_argument("--model-dir", type=Path, required=True)
    args.add_argument("--cache", type=Path, required=True)
    args.add_argument("--chunk-tokens", type=int, default=254)
    args.add_argument("--max-windows", type=int, default=0)
    args.add_argument("--batch-size", type=int, default=128)
    args.add_argument("--dtype", default="bfloat16")
    args.add_argument("--shard", type=int, default=0)
    args.add_argument("--shards", type=int, default=1)
    config = args.parse_args()
    if not 1 <= config.chunk_tokens <= 510 or config.max_windows < 0 or config.batch_size < 1:
        args.error("Invalid chunk or batch settings")
    if not 0 <= config.shard < config.shards:
        args.error("Invalid shard index")
    docs, _ = load_database(config.database, config.layout_database)
    docs = docs[config.shard::config.shards]
    model = BGE(config.model_dir, config.dtype)
    result = collect(model, docs, config.cache, encoder_signature(config.model_dir, config.dtype),
                     config.chunk_tokens, config.max_windows, config.batch_size)
    total = sum(tokens for _, _, tokens, _ in result.values())
    encoded = sum(int((spans[:,1] - spans[:,0]).sum()) for _, spans, _, _ in result.values())
    print(f"Encoded {len(result)} documents and {encoded}/{total} input tokens", flush=True)


if __name__ == "__main__":
    main()
