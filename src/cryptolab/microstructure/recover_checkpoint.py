"""Recover a legacy contract by comparing every feature value to its memmap.

The attention head count cannot be inferred from weights; supply the training
configuration explicitly. Writes a new checkpoint and never modifies the source.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from cryptolab.microstructure.model_artifacts import (
    LEGACY_DROP,
    clean_state_dict,
    feature_matrix,
    validate_features,
)
from cryptolab.microstructure.tcn import TCNv4Pro


def recover(model_path, dataset_dir, features_path, output, attn_heads):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    ck = torch.load(model_path, map_location="cpu", weights_only=True)
    meta = json.loads((Path(dataset_dir) / "meta.json").read_text(encoding="utf-8"))
    if (ck["feat_dim"], ck["seq_len"]) != (meta["feat_dim"], meta["seq_len"]):
        raise ValueError("Checkpoint and dataset dimensions differ")
    parquet = pq.ParquetFile(features_path)
    names = [c for c in parquet.schema_arrow.names if c not in LEGACY_DROP]
    validate_features(names, meta["feat_dim"])
    if parquet.metadata.num_rows != meta["n_flat"]:
        raise ValueError("Parquet and dataset row counts differ")
    x = np.memmap(
        Path(dataset_dir) / meta["X_path"],
        dtype=np.float32,
        mode="r",
        shape=(meta["n_flat"], meta["feat_dim"]),
    )
    offset = 0
    for batch in parquet.iter_batches(batch_size=65536, columns=names):
        values = feature_matrix(batch.to_pandas(), names)
        end = offset + len(values)
        if not np.array_equal(values, x[offset:end]):
            raise ValueError(f"Feature values/order differ from memmap at rows {offset}:{end}")
        offset = end
    if offset != len(x):
        raise ValueError("Incomplete feature comparison")
    state = clean_state_dict(ck["model_state"])
    conv = state["tcn.0.conv.weight_v"]
    layers = len({k.split(".")[1] for k in state if k.startswith("tcn.")})
    config = dict(
        feat_dim=ck["feat_dim"],
        seq_len=ck["seq_len"],
        hidden=state["pos_emb"].shape[2],
        layers=layers,
        kernel=conv.shape[2],
        attn_heads=attn_heads,
        use_se=any(k.startswith("se.") for k in state),
        dropout=0.10,
        proj_dropout=0.05,
        mixer_dropout=0.05,
    )
    model = TCNv4Pro(**config).eval()
    model.load_state_dict(state, strict=True)
    with torch.no_grad():
        result = model(torch.from_numpy(x[: ck["seq_len"]].copy()).unsqueeze(0))
    if not all(torch.isfinite(v).all() for v in result):
        raise ValueError("Recovered model produced nonfinite outputs")
    ck.update(
        model_state=state,
        model_config=config,
        feature_names=names,
        artifact_version=1,
        recovery={
            "source_checkpoint": str(model_path),
            "source_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
            "dataset": str(dataset_dir),
            "features": str(features_path),
            "verified_rows": offset,
            "attn_heads_supplied": attn_heads,
            "note": "Historical feature causality has not been certified.",
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against concurrent recovery processes.
    with output.open("xb") as handle:
        torch.save(ck, handle)
    print(f"Verified {offset:,} rows, {len(names)} ordered features. Saved {output}")
    return ck


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--attn_heads", type=int, required=True)
    args = parser.parse_args()
    recover(args.model, args.dataset, args.features, args.output, args.attn_heads)
