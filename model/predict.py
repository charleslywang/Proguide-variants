from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Training-script candidates: prefer v3.3 (model class is compatible with v3.1/v3.2,
# so old checkpoints can still be loaded). This file only provides the model /
# dataset / collate definitions; all hyper-parameters are restored from the
# `args` stored inside each checkpoint.
MODEL_SCRIPT_CANDIDATES = [
    "model_train.py",
    "dna_rna_sequence_features_v3.3.py",
    "dna_rna_sequence_features_v3.2.py",
    "dna_rna_sequence_features_v3.1_5_discount.py",
]

# Fallback defaults used when an old checkpoint did not save `args`
# (kept for backward compatibility).
DEFAULT_ARGS: Dict[str, Any] = {
    "dna_len": 23,
    "rna_max_len": 128,
    "dynamic_rna_pad": True,
    "d_model": 128,
    "fusion_hidden": 256,
    "dropout": 0.1,
    "no_seq_tf": False,
    "tf_heads": 4,
    "tf_layers": 2,
    "tf_ff": 256,
    "use_film": True,
    "use_cross_attn": True,
    "ca_heads": 4,
    "use_mul_interact": True,
    "out_range_0_100": False,
    "prot_k_tokens": 64,
    "rna_spacer_len": 20,
    "dna_spacer_len": 20,
    "per_protein_head": False,
    "protein_id_emb": False,
    "dual_head_loss": False,
    "label_transform": "none",
    "protein_norm": "none",
    "norm_by_library": False,
}


# -----------------------------
# Module loading
# -----------------------------

def resolve_model_script() -> Path:
    here = Path(__file__).resolve().parent
    for name in MODEL_SCRIPT_CANDIDATES:
        candidate = here / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No training script found (model_train.py / dna_rna_sequence_features_v3.3.py / "
        "v3.2 / v3.1_5_discount.py); cannot rebuild the model architecture. "
        f"Searched in: {here}"
    )


def load_training_module():
    script = resolve_model_script()
    spec = importlib.util.spec_from_file_location("scheme3_train_module", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load training module from: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    print(f"[Model] Model architecture loaded from training script: {script.name}")
    return module


# -----------------------------
# Checkpoint discovery
# -----------------------------

def find_checkpoints(model_dir: Optional[str]) -> List[Path]:
    def scan_directory(root: Path) -> List[Path]:
        patterns = ["*_best_model.pt", "*fold*_best_model.pt", "*A3*best_model.pt"]
        candidates: List[Path] = []
        seen = set()
        for pattern in patterns:
            for p in root.rglob(pattern):
                if p.is_file() and p not in seen:
                    candidates.append(p)
                    seen.add(p)
        return sorted(candidates, key=lambda p: p.stat().st_mtime)

    if model_dir:
        root = Path(model_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Model directory not found: {root}")
        checkpoints = scan_directory(root)
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint files found in directory: {root}")
        return checkpoints

    roots = [
        Path(__file__).resolve().parent / "model_weight",
        Path(__file__).resolve().parent,
        PROJECT_ROOT,
    ]
    candidates: List[Path] = []
    for root in roots:
        if root.exists():
            candidates.extend(scan_directory(root))

    if not candidates:
        raise FileNotFoundError(
            "No saved A3 checkpoint found. "
            "Please train the model once with the training script so it saves *_best_model.pt, "
            "or pass --model_dir explicitly."
        )

    deduped = sorted({p.resolve(): p for p in candidates}.values(), key=lambda p: p.stat().st_mtime)
    return deduped


# -----------------------------
# Checkpoint -> argument restoration
# -----------------------------

def args_from_checkpoint(raw_args: Any) -> argparse.Namespace:
    if raw_args is None:
        return argparse.Namespace()
    if isinstance(raw_args, argparse.Namespace):
        return raw_args
    if isinstance(raw_args, dict):
        return argparse.Namespace(**raw_args)
    raise TypeError(f"Unsupported checkpoint args type: {type(raw_args)!r}")


def saved_args_with_defaults(raw_args: Any) -> argparse.Namespace:
    """Restore the argparse.Namespace saved in a checkpoint and fill in missing keys."""
    ns = args_from_checkpoint(raw_args)
    for key, value in DEFAULT_ARGS.items():
        if not hasattr(ns, key):
            setattr(ns, key, value)
    return ns


def unify_checkpoint(checkpoint: Any, path: Path) -> Dict[str, Any]:
    """Normalize any checkpoint into {'state_dict':..., 'args':..., 'label_info':..., 'protein_names':...}."""
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        ckpt = dict(checkpoint)
    else:
        # Legacy format: a bare state_dict
        ckpt = {"state_dict": checkpoint}
    ckpt.setdefault("args", None)
    ckpt.setdefault("label_info", {"type": "none", "protein_norm": "none", "stats": {}})
    ckpt.setdefault("protein_names", None)
    ckpt["_path"] = path
    return ckpt


# -----------------------------
# Protein order restoration (must match training exactly when protein_id_emb / per_protein_head is used)
# -----------------------------

def _expected_protein_count(state_dict: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """Infer how many proteins were used at training time (embedding table rows / number of heads)."""
    if "prot_id_emb.weight" in state_dict:
        return int(state_dict["prot_id_emb.weight"].shape[0]), "protein_id_emb"
    head_ids = {int(m.group(1)) for k in state_dict for m in [re.match(r"heads\.(\d+)\.", k)] if m}
    if head_ids:
        return len(head_ids), "per_protein_head"
    return None, None


def resolve_protein_names(
    ckpt: Dict[str, Any],
    pred_proteins: List[str],
) -> List[str]:
    """Restore the training-time order of sorted(unique_proteins).

    Priority: checkpoint['protein_names'] > keys of label_info.stats > the prediction set itself.
    When the model uses protein_id_emb / per_protein_head, the order must match training
    exactly, so the result is strictly validated against the state_dict size; a mismatch
    raises an error instead of silently producing wrong predictions.
    """
    pred_proteins = [str(p) for p in pred_proteins]
    state_dict = ckpt["state_dict"]

    names: Optional[List[str]] = None
    source = ""
    for key in ("protein_names", "unique_proteins"):
        val = ckpt.get(key)
        if val:
            names = sorted(map(str, val))
            source = f"checkpoint['{key}']"
            break

    if names is None:
        stats = (ckpt.get("label_info") or {}).get("stats", {}) or {}
        if stats:
            # With norm_by_library the keys look like "Protein@scaffold"; keep the part before '@'
            names = sorted({str(k).split("@")[0] for k in stats.keys()})
            source = "label_info.stats"

    if names is None:
        names = sorted(set(pred_proteins))
        source = "prediction CSV"

    n_expected, why = _expected_protein_count(state_dict)
    if n_expected is not None:
        if len(names) != n_expected:
            raise ValueError(
                f"Cannot restore the training-time protein list: the model uses {why}, which requires "
                f"{n_expected} proteins, but only {len(names)} were obtained from {source}: {names}.\n"
                "Please make sure the prediction CSV contains exactly the same protein set as training, "
                "or retrain once (v3.3 now stores protein_names in the checkpoint)."
            )
        missing = sorted(set(pred_proteins) - set(names))
        if missing:
            raise ValueError(
                f"The prediction CSV contains proteins that never appeared during training: {missing}; "
                f"training proteins are: {names}."
            )
    else:
        # Shared head: the protein index does not affect the result, so a union is fine
        names = sorted(set(names) | set(pred_proteins))

    print(f"[Protein] Protein order source: {source} (n={len(names)}): {names}")
    return names


# -----------------------------
# Label inverse-transform helpers
# -----------------------------

def build_norm_groups(
    df: pd.DataFrame,
    spacer_len: int = 20,
    norm_by_library: bool = False,
    protein_col: str = "Protein",
    rna_col: str = "RNA_Sequence",
) -> List[str]:
    """Build the normalization group key exactly as training does (identical to v3.3 train()).

    norm_by_library=True  : "Protein@scaffold", scaffold = RNA_Sequence.strip().upper()[spacer_len:]
    norm_by_library=False : "Protein"
    """
    if not norm_by_library:
        return df[protein_col].astype(str).tolist()
    rna = df[rna_col].astype(str).str.strip().str.upper()
    return (df[protein_col].astype(str) + "@" + rna.str[int(spacer_len):]).tolist()


def make_inverse_transform(module) -> Callable[..., np.ndarray]:
    """Use the training script's own inverse transform (v3.2+ falls back to global stats for unseen groups)."""
    if hasattr(module, "inverse_label_transform"):
        return module.inverse_label_transform
    raise AttributeError(
        f"{module.__file__} does not provide inverse_label_transform(); cannot invert the predictions."
    )


# -----------------------------
# Dataset preparation
# -----------------------------

def prepare_pred_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    if "Sample_ID" not in out.columns:
        out.insert(0, "Sample_ID", [f"sample_{i}" for i in range(len(out))])
    if "Protein" not in out.columns:
        raise ValueError("Prediction CSV must contain a 'Protein' column.")
    if "DNA_Sequence" not in out.columns:
        raise ValueError("Prediction CSV must contain a 'DNA_Sequence' column.")
    if "RNA_Sequence" not in out.columns:
        raise ValueError("Prediction CSV must contain a 'RNA_Sequence' column.")
    if "Efficiency" not in out.columns:
        out["Efficiency"] = 0.0
    out["Efficiency_Raw"] = out["Efficiency"].astype(float)
    out["Efficiency"] = out["Efficiency"].astype(float)
    return out


# -----------------------------
# Model building / prediction
# -----------------------------

def build_model_from_checkpoint(
    module,
    ckpt: Dict[str, Any],
    prot_store,
    protein_names: List[str],
    device: torch.device,
    saved_args: argparse.Namespace,
):
    model = module.Scheme3CrossAttnModel(
        dna_vocab=len(module.SeqTokenizer("ACGT").vocab),
        rna_vocab=len(module.SeqTokenizer("ACGU").vocab),
        prot_dim=prot_store.prot_dim,
        d_model=getattr(saved_args, "d_model"),
        dropout=getattr(saved_args, "dropout"),
        rna_spacer_len=getattr(saved_args, "rna_spacer_len"),
        dna_spacer_len=getattr(saved_args, "dna_spacer_len"),
        prot_k=getattr(saved_args, "prot_k_tokens"),
        use_seq_tf=not getattr(saved_args, "no_seq_tf"),
        tf_heads=getattr(saved_args, "tf_heads"),
        tf_layers=getattr(saved_args, "tf_layers"),
        tf_ff=getattr(saved_args, "tf_ff"),
        use_film=getattr(saved_args, "use_film"),
        use_cross_attn=getattr(saved_args, "use_cross_attn"),
        ca_heads=getattr(saved_args, "ca_heads"),
        use_mul_interact=getattr(saved_args, "use_mul_interact"),
        fusion_hidden=getattr(saved_args, "fusion_hidden"),
        out_range_0_100=getattr(saved_args, "out_range_0_100"),
        protein_names=list(protein_names),
        per_protein_head=getattr(saved_args, "per_protein_head"),
        protein_id_emb=getattr(saved_args, "protein_id_emb"),
        dual_head=getattr(saved_args, "dual_head_loss"),
    ).to(device)

    state_dict = ckpt.get("state_dict")
    if state_dict is None:
        raise KeyError("Checkpoint does not contain a 'state_dict' payload.")
    model.load_state_dict(state_dict, strict=True)
    return model


@torch.no_grad()
def predict_with_model(
    model,
    loader,
    device: torch.device,
    label_info: Dict[str, Any],
    dual_head: bool,
    inverse_fn: Callable[..., np.ndarray],
) -> np.ndarray:
    """Return raw-scale efficiency predictions, aligned with the input CSV row order.

    dual_head=True : match training/eval behaviour and take the raw-space head yhat[:,1] directly
                     (no inverse transform needed).
    otherwise      : take the transformed-space output yhat[:,0] and invert it
                     (including per-group de-standardization).
    """
    model.eval()
    pred_raw_parts: List[np.ndarray] = []

    for batch in loader:
        for k in ("dna_ids", "dna_mask", "rna_ids", "rna_mask", "prot_tok", "prot_mask"):
            batch[k] = batch[k].to(device, non_blocking=True)
        prot_id = batch.get("prot_id", None)
        if prot_id is not None:
            prot_id = prot_id.to(device, non_blocking=True)

        yhat = model(
            batch["dna_ids"],
            batch["dna_mask"],
            batch["rna_ids"],
            batch["rna_mask"],
            batch["prot_tok"],
            batch["prot_mask"],
            prot_id,
        )

        if dual_head:
            pred_raw = yhat[:, 1].detach().cpu().numpy().reshape(-1)
        else:
            pred_t = yhat[:, 0].detach().cpu().numpy().reshape(-1)
            groups = batch["meta"].get("NormGroup", batch["meta"]["Protein"])
            pred_raw = inverse_fn(pred_t, label_info, proteins=np.asarray(groups, dtype=object))

        pred_raw_parts.append(np.asarray(pred_raw, dtype=np.float64))

    return np.concatenate(pred_raw_parts, axis=0)


# -----------------------------
# main
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="Predict sgRNA efficiency with saved checkpoints (v3.3 compatible).")
    ap.add_argument("--csv", required=True, type=str, help="CSV file containing Sample_ID, Protein, DNA_Sequence, RNA_Sequence and optionally Efficiency.")
    ap.add_argument("--prot_seq_dir", required=True, type=str, help="Directory containing protein embedding files used by the model.")
    ap.add_argument("--model_dir", type=str, default="", help="Directory containing saved checkpoints. If omitted, project output folders are searched automatically.")
    ap.add_argument("--output", type=str, default="", help="Output CSV path. Default: same directory as input with suffix '_pred.csv'.")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    module = load_training_module()
    inverse_fn = make_inverse_transform(module)
    device = torch.device(args.device)

    raw_df = pd.read_csv(args.csv)
    checkpoint_paths = find_checkpoints(args.model_dir)

    all_preds: List[np.ndarray] = []
    result_template: Optional[pd.DataFrame] = None

    for checkpoint_path in checkpoint_paths:
        ckpt = unify_checkpoint(torch.load(checkpoint_path, map_location="cpu"), checkpoint_path)
        label_info = ckpt["label_info"] or {"type": "none", "protein_norm": "none", "stats": {}}
        saved_args = saved_args_with_defaults(ckpt.get("args"))

        pred_df = prepare_pred_df(raw_df)
        pred_df["NormGroup"] = build_norm_groups(
            pred_df,
            spacer_len=int(getattr(saved_args, "rna_spacer_len", 20)),
            norm_by_library=bool(getattr(saved_args, "norm_by_library", False)),
        )

        prot_store = module.ProteinTokenStore(
            args.prot_seq_dir,
            proteins=pred_df["Protein"].astype(str).tolist(),
            k_tokens=int(getattr(saved_args, "prot_k_tokens", 64)),
            dtype=str(getattr(saved_args, "prot_store_dtype", "float16")),
        )

        protein_names = resolve_protein_names(ckpt, pred_df["Protein"].astype(str).tolist())
        prot_name_to_idx = {p: i for i, p in enumerate(protein_names)}

        dataset = module.Cas9SeqDataset(pred_df, prot_store)

        dna_tok = module.SeqTokenizer("ACGT")
        rna_tok = module.SeqTokenizer("ACGU")

        def _collate(batch):
            return module.collate_batch(
                batch,
                dna_tok=dna_tok,
                rna_tok=rna_tok,
                dna_fixed_len=getattr(saved_args, "dna_len", 23),
                rna_max_len=getattr(saved_args, "rna_max_len", 128),
                dynamic_rna_pad=getattr(saved_args, "dynamic_rna_pad", True),
                prot_name_to_idx=prot_name_to_idx,
            )

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=_collate,
        )

        model = build_model_from_checkpoint(module, ckpt, prot_store, protein_names, device, saved_args)
        model.eval()

        dual_head = bool(getattr(saved_args, "dual_head_loss", False))
        fold_preds = predict_with_model(model, loader, device, label_info, dual_head, inverse_fn)
        if len(fold_preds) != len(raw_df):
            raise RuntimeError(
                f"Prediction length mismatch: got {len(fold_preds)} predictions for {len(raw_df)} input rows."
            )
        all_preds.append(np.asarray(fold_preds, dtype=np.float64))

        print(
            f"[OK] {checkpoint_path.name} | dual_head={dual_head} | "
            f"label_transform={label_info.get('type', 'none')} | "
            f"protein_norm={label_info.get('protein_norm', 'none')} | "
            f"norm_by_library={bool(getattr(saved_args, 'norm_by_library', False))}"
        )

    if not all_preds:
        raise RuntimeError("No predictions were generated.")

    avg_preds = np.mean(np.stack(all_preds, axis=0), axis=0)

    # The output must be exactly the input table plus one prediction column.
    if "Pre_Efficiency" in raw_df.columns:
        raise ValueError(
            "Input CSV already contains 'Pre_Efficiency'. Remove or rename it so the output "
            "can contain exactly one additional prediction column."
        )

    out_path = Path(args.output) if args.output else Path(args.csv).with_name(Path(args.csv).stem + "_pred.csv")
    if out_path.resolve() == Path(args.csv).resolve():
        raise ValueError("--output must differ from --csv; the input file is never modified.")

    out_df = raw_df.copy()
    out_df["Pre_Efficiency"] = avg_preds.astype(float)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved predictions to: {out_path}")
    print(f"Loaded checkpoints ({len(checkpoint_paths)}): {[p.name for p in checkpoint_paths]}")


if __name__ == "__main__":
    main()
