"""Shared input and architecture contract for training and inference."""

import numpy as np
import torch

from cryptolab.microstructure.tcn import TCNv4Pro

TARGET_COLUMNS = {"reg_multi_norm", "cls_vol075", "aux_flow", "valid_future"}
LEGACY_DROP = {"timestamp", "mid_price", "microprice_dev_tlag1_z"}


def validate_features(names, feat_dim):
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("feature_names must be an ordered list of column names")
    if len(names) != feat_dim or len(set(names)) != len(names):
        raise ValueError("feature_names must be unique and match feat_dim")
    if TARGET_COLUMNS.intersection(names) or {"timestamp", "mid_price"}.intersection(names):
        raise ValueError("Targets, timestamps and mid_price cannot be model inputs")
    return names


def feature_matrix(df, names):
    validate_features(names, len(names))
    if not df.columns.is_unique:
        raise ValueError("Duplicate dataframe columns")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    values = df.loc[:, names].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Model features contain NaN or infinity")
    return values


def clean_state_dict(state):
    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not {"model_config", "feature_names", "model_state"}.issubset(ck):
        raise ValueError(
            "Checkpoint has no verified input/architecture contract. "
            "Use recover_checkpoint.py with its original dataset and feature parquet."
        )
    config = ck["model_config"]
    required = {"feat_dim", "seq_len", "hidden", "layers", "kernel", "attn_heads", "use_se"}
    if not required.issubset(config):
        raise ValueError(f"Incomplete model_config: missing {sorted(required - config.keys())}")
    validate_features(ck["feature_names"], config["feat_dim"])
    for name in ("feat_dim", "seq_len"):
        if ck.get(name) != config[name]:
            raise ValueError(f"Inconsistent checkpoint {name}")
    model = TCNv4Pro(**config)
    model.load_state_dict(clean_state_dict(ck["model_state"]), strict=True)
    return model.eval().to(device), ck
