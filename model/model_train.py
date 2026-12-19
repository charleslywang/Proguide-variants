#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cas9 editing-efficiency predictor with 5-Fold Cross-Validation
=============================================================

Trains a 5-fold cross-validation model, saves the best model of each fold
as a .pt checkpoint in --model_dir, and writes a single output CSV:
the original input table plus one final column, Pre_Efficiency
(out-of-fold predictions in raw efficiency units).

Optional switches (all default OFF, backward compatible):
  --dual_head_loss / --dual_head_weight : dual heads (log-space + raw-space) mixed loss
  --per_protein_head    : one regression head per protein variant
  --protein_id_emb      : learnable protein-ID embedding added to pooled protein vector
  --protein_norm        : per-protein label standardization (CRISPRon-style)
  --norm_by_library     : group protein_norm by (Protein, scaffold) instead of Protein alone
  --bin_target / --bin_edges / --bin_weight_smooth / --bin_max_weight : bin-loss controls
  --early_stop_metric   : supports val_r2 / val_pearson / val_spearman / val_loss
"""

import argparse
import csv
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

# -----------------------------
# Repro / small utilities
# -----------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_name(name: str) -> str:
    return "".join(c for c in str(name) if c.isalnum() or c in ("_", "-", ".")).rstrip()


def detect_delimiter(path: str, default: str = ",") -> str:
    try:
        with open(path, "r", newline="") as f:
            sample = f.read(8192)
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", "\t", ";"])
        return dialect.delimiter
    except Exception:
        return default


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)
    if len(y_true) < 2:
        return float("nan")
    vx = y_true - y_true.mean()
    vy = y_pred - y_pred.mean()
    denom = (np.sqrt(np.sum(vx * vx)) * np.sqrt(np.sum(vy * vy)) + 1e-12)
    return float(np.sum(vx * vy) / denom)


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties) - the standard
    metric in sgRNA activity prediction (CRISPRon)."""
    from scipy.stats import rankdata
    if len(y_true) < 2:
        return float("nan")
    rt = rankdata(np.asarray(y_true, dtype=np.float64))
    rp = rankdata(np.asarray(y_pred, dtype=np.float64))
    return pearson_corr(rt, rp)


# -----------------------------
# Label transforms
# -----------------------------

def apply_label_transform(
    y: np.ndarray,
    t: str,
    proteins: Optional[List[str]] = None,
    protein_norm: str = "none",
    fit_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """Base transform (none/log1p/zscore/sqrt) + optional per-protein
    standardization (CRISPRon-style: normalize within each protein library).

    If `fit_mask` is provided, all statistics (global mean/std and per-protein
    normalization) are estimated only on samples in that mask, preventing
    train-validation leakage across CV folds.
    """
    info = {"type": t, "protein_norm": protein_norm, "stats": {}}
    y = np.asarray(y, dtype=np.float32).copy()

    if fit_mask is None:
        fit_mask = np.ones(len(y), dtype=bool)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if fit_mask.shape[0] != len(y):
        raise ValueError(f"fit_mask length mismatch: {fit_mask.shape[0]} != {len(y)}")

    if t == "none":
        pass
    elif t == "log1p":
        y = np.log1p(np.clip(y, a_min=0.0, a_max=None))
    elif t == "zscore":
        mean = float(y[fit_mask].mean())
        std = float(y[fit_mask].std() + 1e-8)
        info.update({"mean": mean, "std": std})
        y = (y - mean) / std
    elif t == "sqrt":
        y = np.sqrt(np.clip(y, a_min=0.0, a_max=None))
    else:
        raise ValueError(f"Unknown label_transform: {t}")

    if protein_norm == "standardize" and proteins is not None:
        pa = np.asarray(proteins)
        info["global_mu"] = float(y[fit_mask].mean())
        info["global_sd"] = float(y[fit_mask].std() + 1e-8)
        for p in np.unique(pa[fit_mask]):
            m_fit = (pa == p) & fit_mask
            if not np.any(m_fit):
                continue
            mu = float(y[m_fit].mean())
            sd = float(y[m_fit].std() + 1e-8)
            m_all = pa == p
            y[m_all] = (y[m_all] - mu) / sd
            info["stats"][str(p)] = (mu, sd)
    elif protein_norm not in ("none", "standardize"):
        raise ValueError(f"Unknown protein_norm: {protein_norm}")

    return y, info


def inverse_label_transform(
    y_t: np.ndarray,
    info: dict,
    proteins: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reverse of apply_label_transform. `proteins` (same length as y_t) is
    required only when protein_norm == 'standardize'."""
    protein_norm = info.get("protein_norm", "none")
    y = np.asarray(y_t, dtype=np.float32).copy()

    if protein_norm == "standardize":
        if proteins is None:
            raise ValueError("inverse_label_transform needs `proteins` when protein_norm='standardize'")
        pa = np.asarray(proteins)
        if len(pa) != len(y):
            raise ValueError(f"proteins length mismatch: {len(pa)} != {len(y)}")
        for p in np.unique(pa):
            stats = info["stats"].get(str(p))
            if stats is None:
                mu, sd = info.get("global_mu", 0.0), info.get("global_sd", 1.0)
            else:
                mu, sd = stats
            y[pa == p] = y[pa == p] * sd + mu

    t = info.get("type", "none")
    if t == "none":
        return y
    if t == "log1p":
        return np.expm1(y)
    if t == "zscore":
        return y * info["std"] + info["mean"]
    if t == "sqrt":
        return np.square(y)
    raise ValueError(f"Unknown label_transform: {t}")


# -----------------------------
# Tokenizers
# -----------------------------

class SeqTokenizer:
    def __init__(self, alphabet: str):
        alphabet = alphabet.upper()
        assert "N" not in alphabet
        self.alphabet = alphabet
        self.vocab = list(alphabet) + ["N"]
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.pad_idx = self.stoi["N"]

    def clean(self, seq: str, is_rna: bool) -> str:
        s = str(seq).upper()
        s = s.replace(" ", "").replace("\n", "").replace("\t", "")
        if is_rna:
            s = s.replace("T", "U")
        return s

    def encode(self, seq: str, max_len: Optional[int] = None, is_rna: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        s = self.clean(seq, is_rna=is_rna)
        ids = np.asarray([self.stoi.get(ch, self.pad_idx) for ch in s], dtype=np.int64)

        if max_len is None:
            mask = np.ones((len(ids),), dtype=np.int64)
            return ids, mask

        if len(ids) >= max_len:
            ids = ids[:max_len]
            mask = np.ones((max_len,), dtype=np.int64)
        else:
            pad_len = max_len - len(ids)
            mask = np.concatenate([np.ones((len(ids),), dtype=np.int64),
                                   np.zeros((pad_len,), dtype=np.int64)], axis=0)
            ids = np.concatenate([ids, np.full((pad_len,), self.pad_idx, dtype=np.int64)], axis=0)
        return ids, mask


# -----------------------------
# Protein store
# -----------------------------

@dataclass
class ProteinEntry:
    tokens: np.ndarray
    mask: np.ndarray
    raw_len: int
    dim: int


class ProteinTokenStore:
    def __init__(self, prot_seq_dir: str, proteins: List[str], k_tokens: int = 64, dtype: str = "float16"):
        self.prot_seq_dir = Path(prot_seq_dir)
        if not self.prot_seq_dir.is_dir():
            raise ValueError(f"--prot_seq_dir not found: {prot_seq_dir}")
        self.k_tokens = int(k_tokens)
        self.dtype = dtype

        self.map: Dict[str, ProteinEntry] = {}
        self.prot_dim: Optional[int] = None

        missing = []
        for p in sorted(set(map(str, proteins))):
            s = safe_name(p)
            cand = [
                self.prot_seq_dir / f"{s}.npy",
                self.prot_seq_dir / f"{s}_embeddings.npy",
                self.prot_seq_dir / f"{p}.npy",
            ]
            arr = None
            used = None
            for cp in cand:
                if cp.exists():
                    arr = np.load(cp)
                    used = cp
                    break
            if arr is None:
                missing.append(p)
                continue

            arr = np.asarray(arr)
            if arr.ndim == 1:
                tok = arr.reshape(1, -1)
                mask = np.ones((1,), dtype=np.int64)
                raw_len = 1
                dim = tok.shape[1]
            elif arr.ndim == 2:
                L, Dp = arr.shape
                with torch.no_grad():
                    t = torch.tensor(arr, dtype=torch.float32).T.unsqueeze(0)
                    t2 = F.adaptive_avg_pool1d(t, output_size=self.k_tokens)
                    tok = t2.squeeze(0).T.cpu().numpy()
                mask = np.ones((tok.shape[0],), dtype=np.int64)
                raw_len = int(L)
                dim = int(Dp)
            else:
                raise ValueError(f"Protein embedding must be 1D or 2D, got shape={arr.shape} for {p} ({used})")

            if self.prot_dim is None:
                self.prot_dim = int(dim)
            else:
                if int(dim) != int(self.prot_dim):
                    raise ValueError(f"Protein dim mismatch: {p} got {dim} != {self.prot_dim}")

            if self.dtype == "float16":
                tok = tok.astype(np.float16)
            else:
                tok = tok.astype(np.float32)

            self.map[p] = ProteinEntry(tokens=tok, mask=mask, raw_len=raw_len, dim=dim)

        if missing:
            raise ValueError("Missing protein embeddings for:\n" + "\n".join(missing))

    def __len__(self):
        return len(self.map)

    def get(self, protein: str) -> Tuple[np.ndarray, np.ndarray]:
        e = self.map[str(protein)]
        return e.tokens, e.mask


# -----------------------------
# Dataset
# -----------------------------

class Cas9SeqDataset(Dataset):
    def __init__(self, df: pd.DataFrame, prot_store: ProteinTokenStore):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.prot_store = prot_store

        required = ["Sample_ID", "Protein", "DNA_Sequence", "RNA_Sequence", "Efficiency"]
        for c in required:
            if c not in self.df.columns:
                raise ValueError(f"CSV missing column: {c}")

        self.proteins = self.df["Protein"].astype(str).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        p = str(row["Protein"])
        prot_tok, prot_mask = self.prot_store.get(p)
        return {
            "Sample_ID": str(row["Sample_ID"]),
            "Protein": p,
            "NormGroup": str(row["NormGroup"]) if "NormGroup" in self.df.columns else p,
            "DNA_Sequence": str(row["DNA_Sequence"]).strip(),
            "RNA_Sequence": str(row["RNA_Sequence"]).strip(),
            "y": float(row["Efficiency"]),
            "y_raw": float(row["Efficiency_Raw"]),
            "prot_tok": prot_tok,
            "prot_mask": prot_mask,
        }


# -----------------------------
# 5-Fold Split strategy
# -----------------------------

def generate_kfold_splits_by_protein(
    proteins: List[str],
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:
    rng = np.random.RandomState(seed)
    proteins_arr = np.asarray(proteins)
    uniq = np.unique(proteins_arr)

    fold_indices = [[] for _ in range(n_splits)]

    for p in uniq:
        idx = np.where(proteins_arr == p)[0]
        rng.shuffle(idx)
        splits = np.array_split(idx, n_splits)
        for i in range(n_splits):
            fold_indices[i].extend(splits[i].tolist())

    folds = []
    all_indices = set(range(len(proteins)))
    for test_fold in range(n_splits):
        test_idx = fold_indices[test_fold]
        train_val_idx = list(all_indices - set(test_idx))
        folds.append((train_val_idx, test_idx))

    return folds


# -----------------------------
# Collate
# -----------------------------

def collate_batch(
    batch: List[dict],
    dna_tok: SeqTokenizer,
    rna_tok: SeqTokenizer,
    dna_fixed_len: int = 23,
    rna_max_len: int = 128,
    dynamic_rna_pad: bool = True,
    prot_name_to_idx: Optional[Dict[str, int]] = None,
):
    dna_ids_list, dna_mask_list = [], []
    rna_ids_list, rna_mask_list = [], []
    prot_tok_list, prot_mask_list = [], []
    y_list, y_raw_list, prot_id_list = [], [], []
    meta = {"Sample_ID": [], "Protein": [], "NormGroup": [], "DNA_Sequence": [], "RNA_Sequence": []}

    rna_lengths = [len(rna_tok.clean(x["RNA_Sequence"], is_rna=True)) for x in batch]
    Lr = min(max(rna_lengths), rna_max_len) if dynamic_rna_pad else rna_max_len

    for item in batch:
        dna_ids, dna_mask = dna_tok.encode(item["DNA_Sequence"], max_len=dna_fixed_len, is_rna=False)
        rna_ids, rna_mask = rna_tok.encode(item["RNA_Sequence"], max_len=Lr, is_rna=True)

        dna_ids_list.append(dna_ids)
        dna_mask_list.append(dna_mask)
        rna_ids_list.append(rna_ids)
        rna_mask_list.append(rna_mask)

        prot_tok_list.append(item["prot_tok"])
        prot_mask_list.append(item["prot_mask"])

        y_list.append(item["y"])
        y_raw_list.append(item["y_raw"])
        if prot_name_to_idx is not None:
            prot_id_list.append(prot_name_to_idx[item["Protein"]])

        meta["Sample_ID"].append(item["Sample_ID"])
        meta["Protein"].append(item["Protein"])
        meta["NormGroup"].append(item["NormGroup"])
        meta["DNA_Sequence"].append(item["DNA_Sequence"])
        meta["RNA_Sequence"].append(item["RNA_Sequence"])

    dna_ids = torch.tensor(np.stack(dna_ids_list, axis=0), dtype=torch.long)
    dna_mask = torch.tensor(np.stack(dna_mask_list, axis=0), dtype=torch.long)
    rna_ids = torch.tensor(np.stack(rna_ids_list, axis=0), dtype=torch.long)
    rna_mask = torch.tensor(np.stack(rna_mask_list, axis=0), dtype=torch.long)

    prot_tok = torch.tensor(np.stack(prot_tok_list, axis=0), dtype=torch.float32)
    prot_mask = torch.tensor(np.stack(prot_mask_list, axis=0), dtype=torch.long)

    y = torch.tensor(np.asarray(y_list).reshape(-1, 1), dtype=torch.float32)
    y_raw = torch.tensor(np.asarray(y_raw_list).reshape(-1, 1), dtype=torch.float32)
    prot_id = (torch.tensor(prot_id_list, dtype=torch.long)
               if prot_name_to_idx is not None else None)

    return {
        "dna_ids": dna_ids,
        "dna_mask": dna_mask,
        "rna_ids": rna_ids,
        "rna_mask": rna_mask,
        "prot_tok": prot_tok,
        "prot_mask": prot_mask,
        "y": y,
        "y_raw": y_raw,
        "prot_id": prot_id,
        "meta": meta,
    }


# -----------------------------
# Pooling helpers
# -----------------------------

def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    s = (x * m).sum(dim=1)
    d = m.sum(dim=1).clamp(min=1.0)
    return s / d


def make_prefix_mask(mask: torch.Tensor, k: int) -> torch.Tensor:
    B, L = mask.shape
    pos = torch.arange(L, device=mask.device).unsqueeze(0).expand(B, L)
    return mask * (pos < k).long()


def make_suffix_mask(mask: torch.Tensor, k: int) -> torch.Tensor:
    B, L = mask.shape
    pos = torch.arange(L, device=mask.device).unsqueeze(0).expand(B, L)
    return mask * (pos >= k).long()


# -----------------------------
# Encoders
# -----------------------------

class MultiScaleCNNTokenEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, kernels=(3,5,7,9), dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.kernels = list(kernels)

        n = len(self.kernels)
        base = d_model // n
        rem = d_model - base * n
        ch = [base + (1 if i < rem else 0) for i in range(n)]

        self.branches = nn.ModuleList()
        for c_out, k in zip(ch, self.kernels):
            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(vocab_size, c_out, kernel_size=k, padding=k//2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv1d(c_out, c_out, kernel_size=3, padding=1),
                    nn.GELU(),
                )
            )
        self.proj = nn.Sequential(
            nn.Linear(sum(ch), d_model),
            nn.Dropout(dropout),
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, L = ids.shape
        onehot = F.one_hot(ids, num_classes=self.vocab_size).float()
        x = onehot.permute(0, 2, 1)
        feats = [b(x) for b in self.branches]
        z = torch.cat(feats, dim=1)
        z = z.permute(0, 2, 1)
        z = self.proj(z)
        return z


class TinyTransformer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float, max_len: int):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        x = x + self.pos_emb(pos)
        key_pad = (mask == 0)
        x = self.enc(x, src_key_padding_mask=key_pad)
        x = self.norm(x)
        return x


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, target_dim: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, 2 * target_dim)

    def forward(self, cond: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        gb = self.fc(cond)
        gamma, beta = torch.chunk(gb, 2, dim=-1)
        return gamma * x + beta


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, q: torch.Tensor, q_mask: torch.Tensor, kv: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        kv_kpm = (kv_mask == 0)
        attn, _ = self.mha(query=q, key=kv, value=kv, key_padding_mask=kv_kpm, need_weights=False)
        x = self.ln1(q + attn)
        x2 = self.ff(x)
        x = self.ln2(x + x2)
        x = x * q_mask.unsqueeze(-1).float()
        return x


# -----------------------------
# Full model
# -----------------------------

class Scheme3CrossAttnModel(nn.Module):
    def __init__(
        self,
        dna_vocab: int,
        rna_vocab: int,
        prot_dim: int,
        d_model: int = 128,
        dropout: float = 0.1,
        rna_spacer_len: int = 20,
        dna_spacer_len: int = 20,
        prot_k: int = 64,
        use_seq_tf: bool = True,
        tf_heads: int = 4,
        tf_layers: int = 2,
        tf_ff: int = 256,
        use_film: bool = True,
        use_cross_attn: bool = True,
        ca_heads: int = 4,
        use_mul_interact: bool = True,
        fusion_hidden: int = 256,
        out_range_0_100: bool = False,
        protein_names: Optional[List[str]] = None,
        per_protein_head: bool = False,
        protein_id_emb: bool = False,
        dual_head: bool = False,
    ):
        super().__init__()
        self.rna_spacer_len = int(rna_spacer_len)
        self.dna_spacer_len = int(dna_spacer_len)
        self.use_film = bool(use_film)
        self.use_cross_attn = bool(use_cross_attn)
        self.use_mul_interact = bool(use_mul_interact)
        self.out_range_0_100 = bool(out_range_0_100)
        self.protein_names = sorted(map(str, protein_names)) if protein_names else []
        self.per_protein_head = bool(per_protein_head and self.protein_names)
        self.dual_head = bool(dual_head)
        self.protein_id_emb = bool(protein_id_emb and self.protein_names)

        self.dna_tok_enc = MultiScaleCNNTokenEncoder(dna_vocab, d_model=d_model, kernels=(3,5,7), dropout=dropout)
        self.rna_tok_enc = MultiScaleCNNTokenEncoder(rna_vocab, d_model=d_model, kernels=(3,5,7,9), dropout=dropout)

        self.dna_tf = TinyTransformer(d_model, tf_heads, tf_layers, tf_ff, dropout, max_len=64) if use_seq_tf else None
        self.rna_tf = TinyTransformer(d_model, tf_heads, tf_layers, tf_ff, dropout, max_len=256) if use_seq_tf else None

        self.prot_proj = nn.Sequential(
            nn.Linear(prot_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.prot_tf = TinyTransformer(d_model, tf_heads, 1, tf_ff, dropout, max_len=max(32, prot_k))

        self.prot_pool = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

        if self.use_film:
            self.film_dna = FiLM(d_model, d_model)
            self.film_rna = FiLM(d_model, d_model)

        if self.use_cross_attn:
            self.ca_dna = CrossAttentionBlock(d_model, ca_heads, dropout)
            self.ca_rna = CrossAttentionBlock(d_model, ca_heads, dropout)

        base_feats = 4
        extra_ca = 2 if self.use_cross_attn else 0
        extra_mul = 3 if self.use_mul_interact else 0
        fusion_in = (base_feats + extra_ca + extra_mul) * d_model
        out_dim = 2 if self.dual_head else 1

        def build_head():
            return nn.Sequential(
                nn.Linear(fusion_in, fusion_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_hidden, fusion_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_hidden, out_dim),
            )

        if self.per_protein_head:
            self.head = None
            self.heads = nn.ModuleList([build_head() for _ in self.protein_names])
        else:
            self.head = build_head()
            self.heads = None

        if self.protein_id_emb:
            self.prot_id_emb = nn.Embedding(len(self.protein_names), d_model)

    def forward(self, dna_ids, dna_mask, rna_ids, rna_mask, prot_tok, prot_mask, prot_id=None):
        p = self.prot_proj(prot_tok)
        p = self.prot_tf(p, prot_mask)
        prot_vec = masked_mean_pool(p, prot_mask)
        prot_vec = self.prot_pool(prot_vec)

        if self.protein_id_emb and prot_id is not None:
            prot_vec = prot_vec + self.prot_id_emb(prot_id)

        dna_t = self.dna_tok_enc(dna_ids)
        if self.dna_tf is not None:
            dna_t = self.dna_tf(dna_t, dna_mask)

        rna_t = self.rna_tok_enc(rna_ids)
        if self.rna_tf is not None:
            rna_t = self.rna_tf(rna_t, rna_mask)

        dna_sp_mask = make_prefix_mask(dna_mask, self.dna_spacer_len)
        rna_sp_mask = make_prefix_mask(rna_mask, self.rna_spacer_len)
        rna_sc_mask = make_suffix_mask(rna_mask, self.rna_spacer_len)

        dna_pool = masked_mean_pool(dna_t, dna_sp_mask)
        rna_sp_pool = masked_mean_pool(rna_t, rna_sp_mask)
        sc_den = rna_sc_mask.sum(dim=1, keepdim=True)
        rna_sc_mask_fallback = torch.where(sc_den > 0, rna_sc_mask, rna_mask)
        rna_sc_pool = masked_mean_pool(rna_t, rna_sc_mask_fallback)

        if self.use_film:
            dna_pool = self.film_dna(prot_vec, dna_pool)
            rna_sp_pool = self.film_rna(prot_vec, rna_sp_pool)

        feats = [dna_pool, rna_sp_pool, rna_sc_pool, prot_vec]

        if self.use_cross_attn:
            dna_ca = self.ca_dna(dna_t, dna_sp_mask, p, prot_mask)
            rna_ca = self.ca_rna(rna_t, rna_sp_mask, p, prot_mask)
            dna_ca_pool = masked_mean_pool(dna_ca, dna_sp_mask)
            rna_ca_pool = masked_mean_pool(rna_ca, rna_sp_mask)
            feats.extend([dna_ca_pool, rna_ca_pool])

        if self.use_mul_interact:
            feats.extend([
                dna_pool * prot_vec,
                rna_sp_pool * prot_vec,
                dna_pool * rna_sp_pool,
            ])

        x = torch.cat(feats, dim=-1)

        if self.per_protein_head:
            if prot_id is None:
                raise ValueError("per_protein_head=True requires prot_id in forward()")
            out_dim = 2 if self.dual_head else 1
            y = x.new_zeros(x.size(0), out_dim)
            for pi in range(len(self.protein_names)):
                m = prot_id == pi
                if m.any():
                    y[m] = self.heads[pi](x[m])
        else:
            y = self.head(x)

        if self.out_range_0_100:
            if self.dual_head:
                y = torch.cat([y[:, :1], 100.0 * torch.sigmoid(y[:, 1:])], dim=1)
            else:
                y = 100.0 * torch.sigmoid(y)
        return y


# -----------------------------
# Loss weighting
# -----------------------------

class BinWeightedLoss(nn.Module):
    """Inverse-frequency weighted loss. Binning is applied on `y_raw` (raw
    efficiency) or on `y_true` (transformed label actually seen by the loss).
    Transformed-space binning (default) keeps bin scale consistent with the
    loss being optimized."""

    def __init__(self, base_loss: nn.Module, bin_edges: List[float],
                 bin_weights: List[float], use_raw_target: bool = False):
        super().__init__()
        self.base_loss = base_loss
        self.use_raw_target = bool(use_raw_target)
        self.bin_edges = torch.tensor(bin_edges, dtype=torch.float32)
        self.bin_weights = torch.tensor(bin_weights, dtype=torch.float32)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, y_raw: torch.Tensor) -> torch.Tensor:
        ref = y_raw if self.use_raw_target else y_true
        b = torch.bucketize(ref.squeeze(1), self.bin_edges.to(ref.device))
        w = self.bin_weights.to(ref.device)[b].unsqueeze(1)
        if isinstance(self.base_loss, nn.SmoothL1Loss) or isinstance(self.base_loss, nn.MSELoss):
            per = self.base_loss(y_pred, y_true)
        else:
            per = (y_pred - y_true) ** 2
        return (w * per).mean()


# -----------------------------
# Train / Eval
# -----------------------------

def compute_loss(yhat: torch.Tensor, batch: dict, loss_obj, dual_head: bool, dual_head_weight: float) -> torch.Tensor:
    """Uniform loss for train/eval. dual_head: yhat is (B,2) = [log_space, raw_space]."""
    y = batch["y"]
    if dual_head:
        yhat_log, yhat_raw = yhat[:, :1], yhat[:, 1:]
        if isinstance(loss_obj, BinWeightedLoss):
            loss = loss_obj(yhat_log, y, batch["y_raw"])
        else:
            loss = loss_obj(yhat_log, y)
        loss = loss + dual_head_weight * F.smooth_l1_loss(yhat_raw, batch["y_raw"])
        return loss
    if isinstance(loss_obj, BinWeightedLoss):
        return loss_obj(yhat, y, batch["y_raw"])
    return loss_obj(yhat, y)


@torch.no_grad()
def evaluate(model, loader, device, loss_obj, label_info: dict,
             dual_head: bool, dual_head_weight: float) -> dict:
    """Evaluate and return a dict of metrics in both transformed and raw space."""
    model.eval()
    total = 0.0
    n = 0

    preds_t_list, trues_t_list = [], []
    preds_raw_list, trues_raw_list = [], []
    proteins_list = []
    normgroup_list = []

    for batch in loader:
        for k in ("dna_ids","dna_mask","rna_ids","rna_mask","prot_tok","prot_mask","y","y_raw"):
            batch[k] = batch[k].to(device, non_blocking=True)
        prot_id = batch.get("prot_id", None)
        if prot_id is not None:
            prot_id = prot_id.to(device, non_blocking=True)

        yhat = model(batch["dna_ids"], batch["dna_mask"], batch["rna_ids"], batch["rna_mask"],
                     batch["prot_tok"], batch["prot_mask"], prot_id)
        y_t = batch["y"]

        loss = compute_loss(yhat, batch, loss_obj, dual_head, dual_head_weight)

        bs = y_t.size(0)
        total += float(loss.item()) * bs
        n += bs

        if dual_head:
            preds_t = yhat[:, :1]
            preds_raw = yhat[:, 1:]
        else:
            preds_t = yhat
            preds_raw = None

        preds_t_list.append(preds_t.detach().cpu().numpy().reshape(-1))
        trues_t_list.append(y_t.detach().cpu().numpy().reshape(-1))
        if preds_raw is not None:
            preds_raw_list.append(preds_raw.detach().cpu().numpy().reshape(-1))
        trues_raw_list.append(batch["y_raw"].detach().cpu().numpy().reshape(-1))
        proteins_list.extend(batch["meta"]["Protein"])
        normgroup_list.extend(batch["meta"].get("NormGroup", batch["meta"]["Protein"]))

    preds_t = np.concatenate(preds_t_list, axis=0)
    trues_t = np.concatenate(trues_t_list, axis=0)
    trues_raw = np.concatenate(trues_raw_list, axis=0)

    if dual_head:
        preds_raw = np.concatenate(preds_raw_list, axis=0)
    else:
        preds_raw = inverse_label_transform(preds_t, label_info, proteins=np.asarray(normgroup_list))

    mse_t = float(np.mean((preds_t - trues_t) ** 2))
    pr_t = pearson_corr(trues_t, preds_t)
    r2_t = r2_score(trues_t, preds_t)
    sp_t = spearman_corr(trues_t, preds_t)

    mse_raw = float(np.mean((preds_raw - trues_raw) ** 2))
    pr_raw = pearson_corr(trues_raw, preds_raw)
    r2_raw = r2_score(trues_raw, preds_raw)
    sp_raw = spearman_corr(trues_raw, preds_raw)

    loss_avg = total / max(n, 1)

    return {
        "loss": loss_avg,
        "mse": mse_t, "pearson": pr_t, "r2": r2_t, "spearman": sp_t,
        "preds": preds_t, "trues": trues_t,
        "mse_raw": mse_raw, "pearson_raw": pr_raw, "r2_raw": r2_raw, "spearman_raw": sp_raw,
        "preds_raw": preds_raw, "trues_raw": trues_raw,
    }


# -----------------------------
# Main 5-Fold Training Loop
# -----------------------------

def train(args):
    set_seed(args.seed)

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(min(8, args.cpu_threads))

    if args.gpu < 0 or (not torch.cuda.is_available()):
        device = torch.device("cpu")
        print("[Device] CPU")
    else:
        device = torch.device(f"cuda:{args.gpu}")
        print(f"[Device] cuda:{args.gpu} (total {torch.cuda.device_count()} GPUs)")

    sep = detect_delimiter(args.csv, default=",")
    raw_df = pd.read_csv(args.csv, sep=sep, engine="python")
    print(f"[CSV] loaded: {len(raw_df)} rows, sep='{sep}'")
    required = ["Sample_ID","Protein","DNA_Sequence","RNA_Sequence","Efficiency"]
    for c in required:
        if c not in raw_df.columns:
            raise ValueError(f"CSV missing column: {c}")

    # The output must be exactly the input table plus one prediction column.
    if "Pre_Efficiency" in raw_df.columns:
        raise ValueError(
            "Input CSV already contains 'Pre_Efficiency'. Remove or rename it so the output "
            "can contain exactly one additional prediction column."
        )

    out_path = Path(args.output)
    if out_path.resolve() == Path(args.csv).resolve():
        raise ValueError("--output must differ from --csv; the input file is never modified.")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = raw_df.copy()
    y_raw_all = df["Efficiency"].astype(float).values
    proteins = df["Protein"].astype(str).tolist()
    df["Efficiency_Raw"] = y_raw_all
    df["Efficiency"] = y_raw_all

    if args.dual_head_loss and args.label_transform == "none":
        print("[WARN] --dual_head_loss has no effect when --label_transform none (both heads identical)")

    prot_store = ProteinTokenStore(
        args.prot_seq_dir,
        proteins=proteins,
        k_tokens=args.prot_k_tokens,
        dtype=args.prot_store_dtype,
    )
    print(f"[ProteinStore] proteins={len(prot_store)}, dim={prot_store.prot_dim}, k_tokens={args.prot_k_tokens}")

    dataset = Cas9SeqDataset(df, prot_store)

    dna_tok = SeqTokenizer("ACGT")
    rna_tok = SeqTokenizer("ACGU")

    unique_proteins = sorted(set(dataset.proteins))
    prot_name_to_idx = {p: i for i, p in enumerate(unique_proteins)}
    print(f"[Proteins] {len(unique_proteins)} unique: {unique_proteins}")

    # protein_norm 分组键：默认按蛋白；--norm_by_library 时按 (蛋白, scaffold) 分组
    if args.norm_by_library:
        _rna_s = df["RNA_Sequence"].astype(str).str.strip().str.upper()
        norm_groups = (df["Protein"].astype(str) + "@" + _rna_s.str[args.rna_spacer_len:]).tolist()
        n_groups = len(set(norm_groups))
        print(f"[ProteinNorm] grouping by (Protein, scaffold): {n_groups} groups")
    else:
        norm_groups = proteins

    def _collate(b):
        return collate_batch(
            b, dna_tok=dna_tok, rna_tok=rna_tok,
            dna_fixed_len=args.dna_len,
            rna_max_len=args.rna_max_len,
            dynamic_rna_pad=args.dynamic_rna_pad,
            prot_name_to_idx=prot_name_to_idx,
        )

    # Generate 5-Fold splits
    n_splits = args.n_splits
    folds = generate_kfold_splits_by_protein(dataset.proteins, n_splits=n_splits, seed=args.seed)
    print(f"[Cross-Validation] Initialized {n_splits}-Fold Cross Validation")

    oof_preds_raw = np.zeros(len(dataset), dtype=np.float32)
    oof_trues_raw = y_raw_all.copy()

    fold_metrics = []

    tag_base = (
        f"scheme3_5fold_ca{int(args.use_cross_attn)}_film{int(args.use_film)}_mul{int(args.use_mul_interact)}_"
        f"d{args.d_model}_k{args.prot_k_tokens}_rna{args.rna_max_len}_"
        f"lab{args.label_transform}_pnorm{args.protein_norm}_nbl{int(args.norm_by_library)}_loss{args.loss}{args.loss_weighting}_"
        f"dh{int(args.dual_head_loss)}_pph{int(args.per_protein_head)}_pid{int(args.protein_id_emb)}_seed{args.seed}"
    )

    for fold, (train_val_idx, test_idx) in enumerate(folds):
        print("\n" + "=" * 72)
        print(f">>> Starting Fold {fold + 1} / {n_splits} (Test set size: {len(test_idx)})")
        print("=" * 72)

        val_size = int(len(train_val_idx) * 0.10)
        rng = np.random.RandomState(args.seed + fold)
        shuffled_tv = train_val_idx.copy()
        rng.shuffle(shuffled_tv)

        val_idx = shuffled_tv[:val_size]
        train_idx = shuffled_tv[val_size:]

        train_mask = np.zeros(len(dataset), dtype=bool)
        train_mask[train_idx] = True
        y_train_space, label_info = apply_label_transform(
            y_raw_all,
            args.label_transform,
            proteins=norm_groups,
            protein_norm=args.protein_norm,
            fit_mask=train_mask,
        )

        fold_df = dataset.df.copy()
        fold_df["NormGroup"] = norm_groups
        fold_df["Efficiency_Raw"] = y_raw_all
        fold_df["Efficiency"] = y_train_space
        fold_dataset = Cas9SeqDataset(fold_df, prot_store)

        train_ds = Subset(fold_dataset, train_idx)
        val_ds = Subset(fold_dataset, val_idx)
        test_ds = Subset(fold_dataset, test_idx)

        pin = (device.type == "cuda")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=pin, collate_fn=_collate, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=pin, collate_fn=_collate, drop_last=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=pin, collate_fn=_collate, drop_last=False)

        model = Scheme3CrossAttnModel(
            dna_vocab=len(dna_tok.vocab),
            rna_vocab=len(rna_tok.vocab),
            prot_dim=prot_store.prot_dim,
            d_model=args.d_model,
            dropout=args.dropout,
            rna_spacer_len=args.rna_spacer_len,
            dna_spacer_len=args.dna_spacer_len,
            prot_k=args.prot_k_tokens,
            use_seq_tf=not args.no_seq_tf,
            tf_heads=args.tf_heads,
            tf_layers=args.tf_layers,
            tf_ff=args.tf_ff,
            use_film=args.use_film,
            use_cross_attn=args.use_cross_attn,
            ca_heads=args.ca_heads,
            use_mul_interact=args.use_mul_interact,
            fusion_hidden=args.fusion_hidden,
            out_range_0_100=args.out_range_0_100,
            protein_names=unique_proteins,
            per_protein_head=args.per_protein_head,
            protein_id_emb=args.protein_id_emb,
            dual_head=args.dual_head_loss,
        ).to(device)

        if args.loss == "mse":
            base_loss_mean = nn.MSELoss()
            base_loss_none = nn.MSELoss(reduction="none")
        else:
            base_loss_mean = nn.SmoothL1Loss(beta=args.huber_beta)
            base_loss_none = nn.SmoothL1Loss(beta=args.huber_beta, reduction="none")

        loss_obj = base_loss_mean
        if args.loss_weighting == "bin":
            ref_vals = (y_raw_all[train_idx] if args.bin_target == "raw"
                        else y_train_space[train_idx])
            if args.bin_edges:
                edges = [float(x) for x in args.bin_edges.split(",")]
            else:
                # quantile-based edges on the labels actually seen by the loss
                qt = np.quantile(ref_vals, np.linspace(0.1, 0.9, 9))
                edges = np.unique(np.round(qt, 4)).tolist()
            edges = sorted(set(round(float(e), 4) for e in edges))
            if len(edges) < 1:
                raise ValueError("--bin_edges must contain at least one edge")
            counts = np.zeros(len(edges) + 1, dtype=np.int64)
            bins = np.digitize(ref_vals, edges, right=False)
            for b in bins:
                counts[b] += 1
            freq = counts / max(1, counts.sum())
            w = 1.0 / np.clip(freq, 1e-6, None) ** args.bin_weight_smooth
            w = np.clip(w, a_min=None, a_max=args.bin_max_weight)
            w = w / w.mean()
            loss_obj = BinWeightedLoss(base_loss_none, edges, w.tolist(),
                                       use_raw_target=(args.bin_target == "raw"))
            print(f"[Loss] BinWeightedLoss bin_target={args.bin_target} edges={edges} weights={np.round(w, 3).tolist()}")

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        if args.scheduler == "cosine":
            steps_per_epoch = max(1, len(train_loader))
            total_steps = steps_per_epoch * args.epochs
            warmup_steps = int(total_steps * args.warmup_frac)

            def lr_at_step(step: int):
                if step < warmup_steps:
                    return args.lr * (step + 1) / max(1, warmup_steps)
                t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                cos = 0.5 * (1.0 + math.cos(math.pi * t))
                return args.min_lr + (args.lr - args.min_lr) * cos
            lr_scheduler = None
        else:
            lr_at_step = None
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max" if args.early_stop_metric in ("val_r2", "val_pearson", "val_spearman") else "min",
                factor=0.5, patience=max(2, args.plateau_patience), min_lr=args.min_lr
            )

        scaler = torch.amp.GradScaler('cuda', enabled=(args.amp and device.type == "cuda"))

        best_score = -1e18
        best_state = None
        no_improve = 0
        global_step = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            running = 0.0
            n = 0

            for batch in train_loader:
                for k in ("dna_ids","dna_mask","rna_ids","rna_mask","prot_tok","prot_mask","y","y_raw"):
                    batch[k] = batch[k].to(device, non_blocking=True)
                prot_id = batch.get("prot_id", None)
                if prot_id is not None:
                    prot_id = prot_id.to(device, non_blocking=True)

                if lr_at_step is not None:
                    lr_now = lr_at_step(global_step)
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now
                else:
                    lr_now = opt.param_groups[0]["lr"]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=(args.amp and device.type == "cuda")):
                    yhat = model(batch["dna_ids"], batch["dna_mask"], batch["rna_ids"], batch["rna_mask"],
                                 batch["prot_tok"], batch["prot_mask"], prot_id)
                    loss = compute_loss(yhat, batch, loss_obj, args.dual_head_loss, args.dual_head_weight)

                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()

                bs = batch["y"].size(0)
                running += float(loss.item()) * bs
                n += bs
                global_step += 1

            train_loss = running / max(n, 1)

            val_res = evaluate(
                model, val_loader, device,
                loss_obj if not isinstance(loss_obj, BinWeightedLoss) else base_loss_mean,
                label_info=label_info,
                dual_head=args.dual_head_loss,
                dual_head_weight=args.dual_head_weight,
            )
            val_loss = val_res["loss"]
            val_pr, val_r2, val_sp = val_res["pearson_raw"], val_res["r2_raw"], val_res["spearman_raw"]

            if args.early_stop_metric == "val_r2":
                score = val_r2
            elif args.early_stop_metric == "val_pearson":
                score = val_pr
            elif args.early_stop_metric == "val_spearman":
                score = val_sp
            else:
                score = -val_loss

            if lr_scheduler is not None:
                lr_scheduler.step(score if args.early_stop_metric != "val_loss" else val_loss)

            improved = score > best_score + args.early_stop_min_delta
            if improved:
                best_score = score
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Test evaluation for this fold
        test_res = evaluate(
            model, test_loader, device,
            loss_obj if not isinstance(loss_obj, BinWeightedLoss) else base_loss_mean,
            label_info=label_info,
            dual_head=args.dual_head_loss,
            dual_head_weight=args.dual_head_weight,
        )
        test_mse, test_pr = test_res["mse_raw"], test_res["pearson_raw"]
        test_r2, test_sp = test_res["r2_raw"], test_res["spearman_raw"]

        oof_preds_raw[test_idx] = test_res["preds_raw"]
        fold_metrics.append({"fold": fold, "mse": test_mse, "pearson": test_pr,
                             "r2": test_r2, "spearman": test_sp})

        print(f"[Fold {fold+1} Test Results] MSE={test_mse:.3f} Pearson={test_pr:.3f} R2={test_r2:.3f} Spearman={test_sp:.3f}")

        # Save model for current fold
        model_path = model_dir / f"{tag_base}_fold{fold}_best_model.pt"
        torch.save({"state_dict": model.state_dict(), "args": vars(args), "label_info": label_info,
                    "protein_names": unique_proteins}, model_path)
        print(f"[Save] fold {fold+1} checkpoint: {model_path}")

    # 计算 5 折 OOF 指标
    oof_mse = float(np.mean((oof_preds_raw - oof_trues_raw) ** 2))
    oof_pr = pearson_corr(oof_trues_raw, oof_preds_raw)
    oof_r2 = r2_score(oof_trues_raw, oof_preds_raw)
    oof_sp = spearman_corr(oof_trues_raw, oof_preds_raw)

    metrics_df = pd.DataFrame(fold_metrics)
    mean_mse, std_mse = metrics_df["mse"].mean(), metrics_df["mse"].std()
    mean_pr, std_pr = metrics_df["pearson"].mean(), metrics_df["pearson"].std()
    mean_r2, std_r2 = metrics_df["r2"].mean(), metrics_df["r2"].std()
    mean_sp, std_sp = metrics_df["spearman"].mean(), metrics_df["spearman"].std()

    print("\n" + "=" * 72)
    print(" SUMMARY OF 5-FOLD CROSS-VALIDATION")
    print("=" * 72)
    for idx, row in metrics_df.iterrows():
        print(f"  Fold {int(row['fold'])+1}: MSE = {row['mse']:.3f} | Pearson = {row['pearson']:.3f} | R2 = {row['r2']:.3f} | Spearman = {row['spearman']:.3f}")
    print("-" * 72)
    print(f"  Fold Mean ± Std: MSE = {mean_mse:.3f} ± {std_mse:.3f} | Pearson = {mean_pr:.3f} ± {std_pr:.3f} | R2 = {mean_r2:.3f} ± {std_r2:.3f} | Spearman = {mean_sp:.3f} ± {std_sp:.3f}")
    print(f"  Global OOF Score: MSE = {oof_mse:.3f} | Pearson = {oof_pr:.3f} | R2 = {oof_r2:.3f} | Spearman = {oof_sp:.3f}")
    print("=" * 72)

    # 保存唯一的输出文件：原始输入表 + 一列 Pre_Efficiency（5 折 OOF 预测）
    out_df = raw_df.copy()
    out_df["Pre_Efficiency"] = oof_preds_raw.astype(float)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[Save] predictions: {out_path}")


def main():
    ap = argparse.ArgumentParser()

    # IO
    ap.add_argument("--csv", required=True, type=str)
    ap.add_argument("--prot_seq_dir", required=True, type=str)
    ap.add_argument("--output", required=True, type=str,
                    help="output CSV path")
    ap.add_argument("--model_dir", required=True, type=str,
                    help="directory for per-fold best model .pt files")

    # 5-Fold
    ap.add_argument("--n_splits", default=5, type=int, help="number of CV folds")

    ap.add_argument("--enc", default="onehot", choices=["onehot"])
    ap.add_argument("--arch", default="ms", choices=["ms"])

    # sequence lengths
    ap.add_argument("--dna_len", default=23, type=int)
    ap.add_argument("--rna_max_len", default=128, type=int)
    ap.add_argument("--dynamic_rna_pad", action="store_true")

    # focus lengths
    ap.add_argument("--rna_spacer_len", default=20, type=int)
    ap.add_argument("--dna_spacer_len", default=20, type=int)

    # protein token compression
    ap.add_argument("--prot_k_tokens", default=64, type=int)
    ap.add_argument("--prot_store_dtype", default="float16", choices=["float16","float32"])

    # model size
    ap.add_argument("--d_model", default=128, type=int)
    ap.add_argument("--fusion_hidden", default=256, type=int)
    ap.add_argument("--dropout", default=0.1, type=float)

    # transformer refinement
    ap.add_argument("--no_seq_tf", action="store_true")
    ap.add_argument("--tf_heads", default=4, type=int)
    ap.add_argument("--tf_layers", default=2, type=int)
    ap.add_argument("--tf_ff", default=256, type=int)

    # interactions
    ap.add_argument("--use_film", action="store_true")
    ap.add_argument("--use_cross_attn", action="store_true")
    ap.add_argument("--ca_heads", default=4, type=int)
    ap.add_argument("--use_mul_interact", action="store_true")
    ap.add_argument("--out_range_0_100", action="store_true")

    # training
    ap.add_argument("--loss", default="huber", choices=["mse","huber"])
    ap.add_argument("--huber_beta", default=1.0, type=float)
    ap.add_argument("--loss_weighting", default="none", choices=["none","bin"])
    ap.add_argument("--label_transform", default="none", choices=["none","log1p","zscore","sqrt"])

    # ---- NEW: label / target improvements ----
    ap.add_argument("--protein_norm", default="none", choices=["none","standardize"],
                    help="per-protein (per-library) standardization of labels (CRISPRon-style)")
    ap.add_argument("--norm_by_library", action="store_true",
                    help="group protein_norm by (Protein, scaffold) instead of Protein alone; "
                         "avoids mixing label distributions across libraries of the same protein")
    ap.add_argument("--dual_head_loss", action="store_true",
                    help="dual output heads (log-space + raw-space) mixed loss; fixes high-efficiency underestimation")
    ap.add_argument("--dual_head_weight", default=1.0, type=float,
                    help="weight of the raw-space head in dual-head loss")
    ap.add_argument("--per_protein_head", action="store_true",
                    help="one regression head per protein variant")
    ap.add_argument("--protein_id_emb", action="store_true",
                    help="add a learnable protein-ID embedding to the pooled protein vector")

    # ---- NEW: bin-weighted loss controls ----
    ap.add_argument("--bin_target", default="transformed", choices=["transformed","raw"],
                    help="space used for binning in BinWeightedLoss")
    ap.add_argument("--bin_edges", default="", type=str,
                    help="comma-separated bin edges (raw or transformed space); empty = quantile auto")
    ap.add_argument("--bin_weight_smooth", default=1.0, type=float,
                    help="smoothing exponent: w = (1/freq)^beta")
    ap.add_argument("--bin_max_weight", default=50.0, type=float,
                    help="cap on per-bin weights")

    ap.add_argument("--batch_size", default=256, type=int)
    ap.add_argument("--epochs", default=40, type=int)
    ap.add_argument("--lr", default=3e-4, type=float)
    ap.add_argument("--min_lr", default=1e-6, type=float)
    ap.add_argument("--warmup_frac", default=0.03, type=float)
    ap.add_argument("--weight_decay", default=1e-4, type=float)
    ap.add_argument("--grad_clip", default=1.0, type=float)

    ap.add_argument("--scheduler", default="cosine", choices=["cosine","plateau"])
    ap.add_argument("--plateau_patience", default=4, type=int)

    ap.add_argument("--early_stop_metric", default="val_r2", choices=["val_r2","val_pearson","val_spearman","val_loss"])
    ap.add_argument("--early_stop_patience", default=10, type=int)
    ap.add_argument("--early_stop_min_delta", default=1e-4, type=float)

    ap.add_argument("--num_workers", default=4, type=int)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", default=42, type=int)

    # device
    ap.add_argument("--gpu", default=0, type=int)
    ap.add_argument("--cpu_threads", default=0, type=int)

    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()