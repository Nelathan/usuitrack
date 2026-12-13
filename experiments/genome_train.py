"""Genomic causal pretraining benchmark for UsuiTrack (lab only).

Inspired by HuggingFaceBio's Carbon (Llama-style decoder) adapted for fast
single-GPU pretraining with real data noise and long-range structure:
- 12 layers, d=512, SwiGLU d_ff=2048, GQA 8Q/1KV (exercises full-space narrow
  K/V [64, 512], tracked r=32 Q/O [512, 512], and tracked r=64 MLPs [2048, 512]).
- 3:1 sliding-window RoPE (local) + full-causal NoPE (global, every 4th layer),
  each with tiny-dit's head-RMSNorm + per-query-head zero-value LSE attention sink.
- Raw-base cache streamed from HuggingFaceBio/carbon-pretraining-corpus
  (prokaryote_evo2) with unseen held-out contigs; zero truncation (long contigs
  split cleanly into full chunks + BFD-packed remainders), exact `doc_id`
  `flex_attention` isolation, and on-the-fly 50% reverse-complement + random
  `{0, 1, 2}` bp reading-frame offset into 3-mer tokens (V=66: 64 codons + <N> + <BOS>).
- `--loss ce` (pre-norm rms(x) + zero-init lm_head) or `--loss harmax`
  (cut-harmax Triton kernel, unit-L2 prototypes + un-normed residual).
- Mechanism & biological probes: intra-contig position-binned NLL (long-range
  `ctx_gain`), synonymous-codon prototype clustering, local/global sink
  abstention rate, `weight_reads()`, and `UsuiTrack(diagnostics=True)`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CUT_HARMAX_ROOT = ROOT.parent / "cut-harmax"
if CUT_HARMAX_ROOT.exists() and str(CUT_HARMAX_ROOT) not in sys.path:
    sys.path.insert(0, str(CUT_HARMAX_ROOT))

from usuitrack import Molegrad, UsuiTrack

# ---------------------------------------------------------------- 3-mer vocab & genetic code

BASES = "ACGT"
N_TOK = 64
BOS_TOK = 65
VOCAB_SIZE = 66

_CODON_TO_AA = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "AGT": "S", "AGC": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A", "TAT": "Y", "TAC": "Y",
    "TAA": "*", "TAG": "*", "TGA": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def _build_tables():
    aa_ids = []
    aa_map: dict[str, int] = {}
    for b0 in range(4):
        for b1 in range(4):
            for b2 in range(4):
                codon = BASES[b0] + BASES[b1] + BASES[b2]
                aa_ids.append(aa_map.setdefault(_CODON_TO_AA[codon], len(aa_map)))
    # ASCII byte -> base id: A=0, C=1, G=2, T=3, other=4
    base_lut = np.full(256, 4, dtype=np.uint8)
    for b, ch in enumerate("ACGT"):
        base_lut[ord(ch)] = b
        base_lut[ord(ch.lower())] = b
    # Base complement: A<->T (0<->3), C<->G (1<->2), N->N (4->4)
    comp_lut = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
    return torch.tensor(aa_ids, dtype=torch.long), base_lut, comp_lut


CODON_AA_IDS, _BASE_LUT, _COMP_LUT = _build_tables()


def encode_bases(seq: str) -> np.ndarray:
    return _BASE_LUT[np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)]


def bases_to_3mers(bases: np.ndarray, offset: int = 0, revcomp: bool = False) -> np.ndarray:
    """Convert raw base ids (`0..4`) to 3-mer token ids (`0..64`) with optional RC and frame offset."""
    if revcomp:
        bases = _COMP_LUT[bases[::-1]]
    if offset:
        bases = bases[offset:]
    n3 = (len(bases) // 3) * 3
    if n3 == 0:
        return np.empty(0, dtype=np.uint8)
    tri = bases[:n3].reshape(-1, 3)
    valid = (tri < 4).all(axis=1)
    toks = np.full(len(tri), N_TOK, dtype=np.uint8)
    b0 = tri[valid, 0].astype(np.uint16)
    b1 = tri[valid, 1].astype(np.uint16)
    b2 = tri[valid, 2].astype(np.uint16)
    toks[valid] = (b0 * 16 + b1 * 4 + b2).astype(np.uint8)
    return toks


def prepare_carbon_cache(
    cache_dir: Path,
    subset: str = "prokaryote_evo2",
    shard: str = "000_data_00000.parquet",
    train_row_groups: int = 25,
    val_row_groups: int = 2,
) -> tuple[Path, Path]:
    """Stream selected parquet row-groups via HTTP range requests into raw-base `.bases.bin` + `.offs.npy`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{subset}_rg{train_row_groups}_v{val_row_groups}"
    train_base = cache_dir / f"{tag}_train"
    val_base = cache_dir / f"{tag}_val"
    if (
        train_base.with_suffix(".bases.bin").exists()
        and train_base.with_suffix(".offs.npy").exists()
        and val_base.with_suffix(".bases.bin").exists()
        and val_base.with_suffix(".offs.npy").exists()
    ):
        return train_base, val_base

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    path = f"datasets/HuggingFaceBio/carbon-pretraining-corpus/{subset}/{shard}"
    print(f"[DATA] opening remote parquet {path} ...", flush=True)
    fs = HfFileSystem()
    pf = pq.ParquetFile(path, filesystem=fs)
    n_rg = pf.num_row_groups
    assert train_row_groups + val_row_groups <= n_rg, f"requested {train_row_groups}+{val_row_groups} > {n_rg} row groups"

    def dump_rgs(rg_indices: list[int], prefix: Path) -> None:
        bin_tmp = prefix.with_suffix(".bases.bin.tmp")
        offs = [0]
        total = 0
        with open(bin_tmp, "wb") as f:
            for i, rg in enumerate(rg_indices):
                tbl = pf.read_row_group(rg, columns=["text"])
                for s in tbl["text"].to_pylist():
                    if not s or len(s) < 12:
                        continue
                    arr = encode_bases(s)
                    f.write(arr.tobytes())
                    total += len(arr)
                    offs.append(total)
                if (i + 1) % 5 == 0 or i + 1 == len(rg_indices):
                    print(
                        f"[DATA] {prefix.name}: {i+1}/{len(rg_indices)} row groups -> "
                        f"{len(offs)-1} contigs, {total/1e6:.1f}M bp",
                        flush=True,
                    )
        np.save(prefix.with_suffix(".offs.npy"), np.asarray(offs, dtype=np.int64))
        bin_tmp.replace(prefix.with_suffix(".bases.bin"))

    # Hold out the far end of the shard so validation contigs never overlap train contigs.
    dump_rgs(list(range(n_rg - val_row_groups, n_rg)), val_base)
    dump_rgs(list(range(train_row_groups)), train_base)
    return train_base, val_base


class PackedContigLoader:
    """Zero-truncation BFD packer over raw-base contigs with exact `doc_id` and intra-contig positions.

    Contigs longer than `seq_len` 3-mers are pre-indexed into `seq_len`-prediction chunks (1-codon overlap,
    never truncated) and shuffled globally at the chunk level so megabase bacterial chromosomes never flood
    consecutive batches with a single organism. Chunks are packed via Best-Fit Decreasing over a rolling
    window for ~100% bin fill with zero cross-contig attention leakage.
    """

    def __init__(
        self,
        bases: np.ndarray,
        offs: np.ndarray,
        seq_len: int,
        batch: int,
        device: torch.device,
        *,
        revcomp: bool = True,
        random_frame: bool = True,
        pack_window: int = 64,
        seed: int = 1,
    ):
        self.bases = bases
        self.offs = offs
        self.n_contigs = len(offs) - 1
        self.seq_len = seq_len
        self.batch = batch
        self.device = device
        self.revcomp = revcomp
        self.random_frame = random_frame
        self.pack_window = pack_window
        self.rng = np.random.default_rng(seed)

        lens = np.diff(offs)
        valid_cids = np.flatnonzero(lens >= 6)
        bp_step = 3 * seq_len
        counts = (lens[valid_cids] // 3 + seq_len - 1) // seq_len
        cids = np.repeat(valid_cids, counts)
        cum = np.cumsum(counts)
        k = np.arange(len(cids), dtype=np.int64) - np.repeat(cum - counts, counts)
        c_start = offs[cids]
        c_end = offs[cids + 1]
        self._chunk_bos = k == 0
        self._chunk_start = np.where(self._chunk_bos, c_start, c_start + k * bp_step - 3)
        self._chunk_end = np.minimum(c_end, c_start + (k + 1) * bp_step + 2)
        self.n_chunks = len(cids)
        self._order = self.rng.permutation(self.n_chunks)
        self._cursor = 0
        self._ready_bins: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    @classmethod
    def from_cache(cls, prefix: Path, seq_len: int, batch: int, device: torch.device, **kwargs) -> PackedContigLoader:
        bases = np.memmap(prefix.with_suffix(".bases.bin"), dtype=np.uint8, mode="r")
        offs = np.load(prefix.with_suffix(".offs.npy"))
        return cls(bases, offs, seq_len, batch, device, **kwargs)

    @classmethod
    def synthetic(cls, n_contigs: int, seq_len: int, batch: int, device: torch.device, seed: int = 1) -> PackedContigLoader:
        rng = np.random.default_rng(seed)
        lens = rng.integers(seq_len, 4 * seq_len, size=n_contigs)
        offs = np.zeros(n_contigs + 1, dtype=np.int64)
        np.cumsum(lens, out=offs[1:])
        bases = rng.integers(0, 4, size=int(offs[-1]), dtype=np.uint8)
        return cls(bases, offs, seq_len, batch, device, revcomp=True, random_frame=True, seed=seed)

    def _next_chunk(self) -> np.ndarray | None:
        if self._cursor >= self.n_chunks:
            self._order = self.rng.permutation(self.n_chunks)
            self._cursor = 0
        idx = int(self._order[self._cursor])
        self._cursor += 1
        raw = self.bases[int(self._chunk_start[idx]) : int(self._chunk_end[idx])]
        rc = bool(self.revcomp and self.rng.random() < 0.5)
        offset = int(self.rng.integers(0, 3)) if self.random_frame else 0
        toks = bases_to_3mers(raw, offset=offset, revcomp=rc)
        if self._chunk_bos[idx]:
            if len(toks) < 1:
                return None
            n = min(len(toks), self.seq_len)
            out = np.empty(n + 1, dtype=np.uint8)
            out[0] = BOS_TOK
            out[1:] = toks[:n]
            return out
        if len(toks) < 2:
            return None
        return toks[: self.seq_len + 1]

    def _fill_bins(self) -> None:
        items: list[np.ndarray] = []
        while len(items) < self.pack_window:
            ch = self._next_chunk()
            if ch is not None:
                items.append(ch)
        # Best-Fit Decreasing over the window, then shuffle bin order so full-length and multi-doc bins mix.
        items.sort(key=len, reverse=True)
        cap = self.seq_len + 1
        bin_seqs: list[list[np.ndarray]] = []
        bin_rem: list[int] = []
        for ch in items:
            clen = len(ch)
            best_i = -1
            best_rem = cap + 1
            for i, rem in enumerate(bin_rem):
                if clen <= rem < best_rem:
                    best_i = i
                    best_rem = rem
            if best_i >= 0:
                bin_seqs[best_i].append(ch)
                bin_rem[best_i] -= clen
            else:
                bin_seqs.append([ch])
                bin_rem.append(cap - clen)
        order = self.rng.permutation(len(bin_seqs))

        for bi in order:
            seqs = bin_seqs[int(bi)]
            toks = np.full(cap, BOS_TOK, dtype=np.int64)
            doc_ids = np.full(self.seq_len, -1, dtype=np.int32)
            pos_in_doc = np.full(self.seq_len, -1, dtype=np.int32)
            cur = 0
            for d_idx, ch in enumerate(seqs):
                n = len(ch)
                toks[cur : cur + n] = ch
                # Positions `cur .. cur + n - 2` predict targets `cur + 1 .. cur + n - 1` inside doc `d_idx`.
                n_pred = min(n - 1, self.seq_len - cur)
                if n_pred > 0:
                    doc_ids[cur : cur + n_pred] = d_idx
                    pos_in_doc[cur : cur + n_pred] = np.arange(n_pred, dtype=np.int32)
                cur += n
            self._ready_bins.append((toks, doc_ids, pos_in_doc))

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        while len(self._ready_bins) < self.batch:
            self._fill_bins()
        picked = self._ready_bins[: self.batch]
        self._ready_bins = self._ready_bins[self.batch :]
        toks = torch.from_numpy(np.stack([p[0] for p in picked])).to(self.device, non_blocking=True)
        doc_ids = torch.from_numpy(np.stack([p[1] for p in picked])).to(self.device, non_blocking=True)
        pos_in_doc = torch.from_numpy(np.stack([p[2] for p in picked])).to(self.device, non_blocking=True)
        return toks, doc_ids, pos_in_doc

    def fixed_batches(self, n_batches: int) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        return [self.next_batch() for _ in range(n_batches)]


# ---------------------------------------------------------------- model


def rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],))


class Rotary(nn.Module):
    def __init__(self, head_dim: int, length: int, base: float = 10_000.0):
        super().__init__()
        freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        ang = torch.arange(length).float()[:, None] * freq[None]
        self.register_buffer("cos", ang.cos()[None, None, :, :], persistent=False)  # [1, 1, L, D/2]
        self.register_buffer("sin", ang.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, H, L, D]
        x1, x2 = x.chunk(2, dim=-1)
        c, s = self.cos[:, :, : x.shape[2]], self.sin[:, :, : x.shape[2]]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def linear(fan_in: int, fan_out: int, zero: bool = False) -> nn.Linear:
    lin = nn.Linear(fan_in, fan_out, bias=False)
    if zero:
        nn.init.zeros_(lin.weight)
    else:
        bound = math.sqrt(3) * 0.5 * fan_in ** -0.5
        nn.init.uniform_(lin.weight, -bound, bound)
    return lin


def make_doc_masks(
    doc_ids: torch.Tensor, window: int
) -> tuple[BlockMask | torch.Tensor, BlockMask | torch.Tensor]:
    """Build exact per-document causal sliding-window and global causal masks from `doc_ids [B, L]`."""
    bsz, seq_len = doc_ids.shape
    if doc_ids.is_cuda:
        def swa_mod(b, _h, q_idx, kv_idx):
            same = (doc_ids[b, q_idx] >= 0) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
            return same & (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)

        def causal_mod(b, _h, q_idx, kv_idx):
            same = (doc_ids[b, q_idx] >= 0) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
            return same & (q_idx >= kv_idx)

        return (
            create_block_mask(swa_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=doc_ids.device),
            create_block_mask(causal_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=doc_ids.device),
        )
    q = torch.arange(seq_len, device=doc_ids.device)[:, None]
    kv = torch.arange(seq_len, device=doc_ids.device)[None, :]
    same = (doc_ids[:, :, None] >= 0) & (doc_ids[:, :, None] == doc_ids[:, None, :])
    causal = same & (q >= kv)
    swa = causal & ((q - kv) < window)
    return swa, causal


_compiled_flex_attention = torch.compile(flex_attention)


def _attn_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: BlockMask | torch.Tensor, enable_gqa: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention output `[B, H, L, D]` and natural-log softmax normalizer `lse` `[B, H, L]` (fp32)."""
    if isinstance(mask, BlockMask):
        fn = flex_attention if torch.compiler.is_compiling() else _compiled_flex_attention
        out, aux = fn(q, k, v, block_mask=mask, enable_gqa=enable_gqa, return_aux=AuxRequest(lse=True))
        return out, aux.lse
    if enable_gqa:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = (q.float() @ k.float().transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    # Guard all-masked pad queries with self-attend so logsumexp stays finite (pad targets are masked out).
    eye = torch.eye(q.shape[2], dtype=torch.bool, device=q.device)
    safe_mask = mask | (~mask.any(dim=-1, keepdim=True) & eye)
    scores = scores.masked_fill(~safe_mask[:, None], float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse[..., None])
    out = (probs @ v.float()).to(q.dtype)
    return out, lse


class Block(nn.Module):
    def __init__(self, d: int, heads: int, kv_heads: int, d_ff: int, length: int, is_global: bool):
        super().__init__()
        assert d % heads == 0 and heads % kv_heads == 0
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = d // heads
        self.is_global = is_global

        self.q_proj = linear(d, heads * self.head_dim)
        self.k_proj = linear(d, kv_heads * self.head_dim)
        self.v_proj = linear(d, kv_heads * self.head_dim)
        self.o_proj = linear(d, d, zero=True)
        # Per-query-head zero-value attention sink (tiny-dit pattern; excluded from UsuiTrack).
        self.null_key = nn.Parameter(torch.zeros(heads, self.head_dim))

        self.gate_proj = linear(d, d_ff)
        self.up_proj = linear(d, d_ff)
        self.down_proj = linear(d_ff, d, zero=True)
        self.rotary = None if is_global else Rotary(self.head_dim, length)
        self.last_sink_abstain: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, attn_mask: BlockMask | torch.Tensor, record_sink: bool = False) -> torch.Tensor:
        b, l, d = x.shape
        h = rms(x)
        q = self.q_proj(h).view(b, l, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, l, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, l, self.kv_heads, self.head_dim).transpose(1, 2)
        q_normed, k = rms(q), rms(k)
        q = self.rotary(q_normed) if self.rotary is not None else q_normed
        if self.rotary is not None:
            k = self.rotary(k)

        read, lse = _attn_with_lse(q, k, v, attn_mask, enable_gqa=(self.kv_heads != self.heads))
        # Head RMSNorm before the sink gate decouples v_proj norm from head abstention (tiny-dit).
        read = rms(read)
        # Softmax with a null key of logit b and value 0 is sigmoid(lse - b) * softmax(s)V;
        # meets q_normed pre-RoPE so the sink logit is position-independent.
        null_logit = (q_normed.float() @ self.null_key[:, :, None].float()).squeeze(-1)  # [B, H, L]
        keep_mass = torch.sigmoid(lse - (self.head_dim ** -0.5) * null_logit)
        if record_sink:
            self.last_sink_abstain = (1.0 - keep_mass).detach().mean()
        read = read * keep_mass[..., None].to(read.dtype)
        x = x + self.o_proj(read.transpose(1, 2).reshape(b, l, d))
        hm = rms(x)
        return x + self.down_proj(F.silu(self.gate_proj(hm)) * self.up_proj(hm))


class GenomeTransformer(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int,
        layers: int,
        heads: int,
        kv_heads: int,
        d_ff: int,
        length: int,
        global_every: int = 4,
        loss_type: str = "ce",
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            Block(d, heads, kv_heads, d_ff, length, is_global=((i + 1) % global_every == 0))
            for i in range(layers)
        )
        self.head = linear(d, vocab, zero=(loss_type == "ce"))
        if loss_type == "harmax":
            # Unit-L2 prototypes AND unit-L2 initial residual (std = d^-0.5); no final RMSNorm so the
            # residual keeps its radial degree of freedom in R^d (Baek et al. 2025).
            nn.init.normal_(self.embed.weight, std=d ** -0.5)
            nn.init.normal_(self.head.weight, std=d ** -0.5)
        self.loss_type = loss_type
        self.checkpoint = grad_checkpoint

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        masks: tuple[BlockMask | torch.Tensor, BlockMask | torch.Tensor],
        record_sink: bool = False,
    ) -> torch.Tensor:
        swa_mask, causal_mask = masks
        x = self.embed(tokens)
        for blk in self.blocks:
            orig = getattr(blk, "_orig_mod", blk)
            mask = causal_mask if orig.is_global else swa_mask
            if record_sink:
                x = orig(x, mask, record_sink=True)
            elif self.checkpoint and torch.is_grad_enabled():
                x = checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        return x if self.loss_type == "harmax" else rms(x)


def compute_loss(
    model: GenomeTransformer,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    loss_type: str,
    harmax_n: float | None = None,
    harmax_eps: float = 1e-6,
    reduction: str = "mean",
) -> torch.Tensor:
    masked_targets = torch.where(valid_mask, targets, torch.full_like(targets, -100))
    if loss_type == "ce":
        logits = model.head(hidden).float()
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            masked_targets.reshape(-1),
            ignore_index=-100,
            reduction=reduction,
        )
    from cut_harmax import cut_harmax_loss

    e = hidden.float()
    c = model.head.weight.float()
    return cut_harmax_loss(
        e, c, masked_targets, n=harmax_n, ignore_index=-100, reduction=reduction, shift=False, eps=harmax_eps
    )


# ---------------------------------------------------------------- optimizers, schedules & probes


def matrix_roles(model: GenomeTransformer) -> dict[torch.Tensor, str]:
    roles: dict[torch.Tensor, str] = {}
    for name, p in model.blocks.named_parameters():
        if p.ndim != 2 or "null_key" in name:
            continue
        leaf = name.rsplit(".", 2)[-2]
        if leaf in ("k_proj", "v_proj"):
            roles[p] = "kv"
        elif leaf == "q_proj":
            roles[p] = "q"
        elif leaf == "o_proj":
            roles[p] = "o"
        else:
            roles[p] = "mlp"
    return roles


def build_optimizers(model: GenomeTransformer, a, device: torch.device):
    # Exclude null_key (per-head attention sink, not a shared linear map) from UsuiTrack.
    matrices = [p for n, p in model.blocks.named_parameters() if p.ndim == 2 and "null_key" not in n] if a.opt == "usuitrack" else []
    rest = [p for p in model.parameters() if not any(p is q for q in matrices)]
    adamw = torch.optim.AdamW(rest, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=device.type == "cuda")
    if a.opt == "adamw":
        return [adamw], [a.lr], rest, None
    by_fan_out: dict[int, list[torch.Tensor]] = {}
    for p in matrices:
        by_fan_out.setdefault(p.shape[0], []).append(p)
    groups = [{"params": ps, "step_rule": "fixed", "norm_bounds": (None, math.sqrt(f))} for f, ps in by_fan_out.items()]
    usui = UsuiTrack(groups, lr=a.usui_lr, beta=a.beta, rank_fraction=a.rank_fraction, diagnostics=a.diagnostics)
    mole = Molegrad(model, usui) if a.molegrad else None
    return [usui, adamw], [a.usui_lr, a.lr], rest, mole


def lr_factor(step: int, steps: int, warmup: int, schedule: str, cooldown: float = 0.2,
              log_rho: float = 0.15, final_ratio: float = 0.0) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    r = (step - warmup) / max(steps - warmup, 1)
    if schedule == "wsd":
        cool = int(cooldown * steps)
        frac = min(1.0, (steps - step) / cool) if cool else 1.0
        return final_ratio + (1.0 - final_ratio) * frac
    if schedule == "log":
        shape = math.log(1.0 + r / log_rho) / math.log(1.0 + 1.0 / log_rho)
        return final_ratio + (1.0 - final_ratio) * (1.0 - shape)
    if schedule == "msqrt":
        return final_ratio + (1.0 - final_ratio) * (1.0 - math.sqrt(r))
    if schedule == "cosine":
        return final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + math.cos(math.pi * r))
    raise ValueError(f"unknown schedule {schedule!r}")


@torch.no_grad()
def codon_clustering_score(head_weight: torch.Tensor) -> tuple[float, float]:
    """Synonymous-codon clustering in the 64 codon prototypes: `(cos_gap, dist_ratio)`."""
    w = head_weight[:64].detach().float().cpu()
    if w.norm() == 0:
        return 0.0, 1.0
    aa = CODON_AA_IDS
    same = (aa[:, None] == aa[None, :]) & (~torch.eye(64, dtype=torch.bool))
    diff = aa[:, None] != aa[None, :]
    wn = F.normalize(w, dim=-1)
    cos = wn @ wn.T
    dist = torch.cdist(w, w)
    cos_gap = (cos[same].mean() - cos[diff].mean()).item()
    dist_ratio = (dist[same].mean() / dist[diff].mean().clamp_min(1e-8)).item()
    return cos_gap, dist_ratio


@torch.no_grad()
def evaluate(
    model: GenomeTransformer,
    val_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    a,
) -> dict:
    model.eval()
    device = next(model.parameters()).device
    total_loss, total_toks = 0.0, 0
    bin_bounds = [(0, 128), (128, 512), (512, a.seq_len)]
    bin_loss = [0.0] * len(bin_bounds)
    bin_cnt = [0] * len(bin_bounds)
    sink_local, sink_global = [], []

    for toks, doc_ids, pos_in_doc in val_batches:
        inp, tgt = toks[:, :-1], toks[:, 1:]
        valid = (doc_ids >= 0) & (tgt != BOS_TOK)
        masks = make_doc_masks(doc_ids, a.window)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
            hidden = model.forward_hidden(inp, masks, record_sink=True)
        per_tok = compute_loss(model, hidden, tgt, valid, a.loss, a.harmax_n, a.harmax_eps, reduction="none").view_as(tgt)
        total_loss += per_tok[valid].sum().item()
        total_toks += int(valid.sum().item())
        for bi, (lo, hi) in enumerate(bin_bounds):
            in_bin = valid & (pos_in_doc >= lo) & (pos_in_doc < hi)
            cnt = int(in_bin.sum().item())
            if cnt > 0:
                bin_loss[bi] += per_tok[in_bin].sum().item()
                bin_cnt[bi] += cnt
        for blk in model.blocks:
            orig = getattr(blk, "_orig_mod", blk)
            if orig.last_sink_abstain is not None:
                (sink_global if orig.is_global else sink_local).append(orig.last_sink_abstain.item())

    nll = total_loss / max(total_toks, 1)
    bins = [bl / max(bc, 1) if bc > 0 else float("nan") for bl, bc in zip(bin_loss, bin_cnt)]
    cos_gap, dist_ratio = codon_clustering_score(model.head.weight)
    model.train()
    return {
        "nll": nll,
        "bpb": nll / (3.0 * math.log(2.0)),
        "nll_short": bins[0],
        "nll_mid": bins[1],
        "nll_long": bins[2],
        "ctx_gain": bins[0] - bins[2] if not math.isnan(bins[2]) else float("nan"),
        "codon_cos_gap": cos_gap,
        "codon_dist_ratio": dist_ratio,
        "sink_local": sum(sink_local) / max(len(sink_local), 1) if sink_local else float("nan"),
        "sink_global": sum(sink_global) / max(len(sink_global), 1) if sink_global else float("nan"),
    }


# ---------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description="Causal 3-mer genomic pretraining bench for UsuiTrack.")
    p.add_argument("--subset", default="prokaryote_evo2", help="HuggingFaceBio/carbon-pretraining-corpus subset")
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/usuitrack/carbon_bases")
    p.add_argument("--train-row-groups", type=int, default=25)
    p.add_argument("--val-row-groups", type=int, default=2)
    p.add_argument("--synthetic-smoke", action="store_true", help="skip HF download and use synthetic contigs for wiring tests")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=1)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--window", type=int, default=256, help="sliding window length (3-mer tokens) for local RoPE layers")
    p.add_argument("--global-every", type=int, default=4, help="every Nth layer uses full causal NoPE attention (default 4 = 3:1)")
    p.add_argument("--loss", choices=["ce", "harmax"], default="ce")
    p.add_argument("--harmax-n", type=float, default=None, help="HarMax exponent (defaults to sqrt(d))")
    p.add_argument("--harmax-eps", type=float, default=1e-6)
    p.add_argument("--revcomp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--random-frame", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--opt", choices=["usuitrack", "adamw"], default="usuitrack")
    p.add_argument("--usui-lr", type=float, default=0.02)
    p.add_argument("--beta", type=float, default=0.95)
    p.add_argument("--rank-fraction", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=3e-3, help="AdamW lr (embed/head/null_key, or full model under --opt adamw)")
    p.add_argument("--fallback-grad-clip", type=float, default=10.0, help="global grad-norm clip on fallback AdamW params (0 disables)")
    p.add_argument("--molegrad", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--batch", type=int, default=16, help="micro-batch size per forward/backward")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--warmup", type=int, default=250)
    p.add_argument("--schedule", choices=["wsd", "log", "msqrt", "cosine"], default="wsd")
    p.add_argument("--cooldown", type=float, default=0.2)
    p.add_argument("--log-rho", type=float, default=0.15)
    p.add_argument("--final-ratio", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wandb-run", default="")
    p.add_argument("--wandb-entity", default="pink-marker")
    p.add_argument("--wandb-project", default="usui-genome")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    a = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)

    if a.synthetic_smoke:
        train_loader = PackedContigLoader.synthetic(64, a.seq_len, a.batch, device, seed=a.seed)
        val_loader = PackedContigLoader.synthetic(32, a.seq_len, a.batch, device, seed=10_000)
    else:
        train_pref, val_pref = prepare_carbon_cache(
            a.cache_dir, a.subset, train_row_groups=a.train_row_groups, val_row_groups=a.val_row_groups
        )
        train_loader = PackedContigLoader.from_cache(
            train_pref, a.seq_len, a.batch, device, revcomp=a.revcomp, random_frame=a.random_frame, seed=a.seed
        )
        val_loader = PackedContigLoader.from_cache(
            val_pref, a.seq_len, a.batch, device, revcomp=False, random_frame=False, seed=10_000
        )
    val_batches = val_loader.fixed_batches(a.val_batches)

    model = GenomeTransformer(
        VOCAB_SIZE, a.d, a.layers, a.heads, a.kv_heads, a.d_ff, a.seq_len,
        global_every=a.global_every, loss_type=a.loss, grad_checkpoint=a.grad_checkpoint,
    ).to(device)
    opts, peaks, fallback_params, _mole = build_optimizers(model, a, device)
    usui = opts[0] if a.opt == "usuitrack" else None
    roles = matrix_roles(model) if usui is not None else None
    if a.compile and device.type == "cuda":
        for i, blk in enumerate(model.blocks):
            model.blocks[i] = torch.compile(blk)

    n_block_params = sum(p.numel() for n, p in model.blocks.named_parameters() if p.ndim == 2 and "null_key" not in n)
    n_total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[GENOME] d={a.d} L={a.layers} Q={a.heads} KV={a.kv_heads} d_ff={a.d_ff} seq={a.seq_len} win={a.window} "
        f"loss={a.loss} sched={a.schedule} bs={a.batch}x{a.grad_accum} params={n_total_params/1e6:.2f}M "
        f"(matrices={n_block_params/1e6:.2f}M, {100*n_block_params/n_total_params:.1f}%)",
        flush=True,
    )

    wandb_run = None
    if a.wandb_run:
        import wandb
        wandb_run = wandb.init(project=a.wandb_project, entity=a.wandb_entity, name=a.wandb_run, config=vars(a))

    log, t0 = [], time.time()
    loss_acc, loss_n = 0.0, 0
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, "time": time.time() - t0, **evaluate(model, val_batches, a)}
            diag_str = ""
            if usui is not None:
                wr = usui.weight_reads(roles=roles)
                diag = usui.pop_diagnostics() if step > 0 and a.diagnostics else {}
                row["weight_reads"] = wr
                row["diagnostics"] = diag
                diag_str = (
                    f" | nr={wr['weights/norm_ratio']:.3f} sr={wr['weights/stable_rank']:.3f}"
                    f" part={wr['weights/participation']:.3f}"
                )
                if diag:
                    diag_str += (
                        f" cos={diag.get('grad_moment_cosine', float('nan')):+.3f}"
                        f" mpr={diag.get('moment_participation', float('nan')):.2f}"
                        f" spd={diag.get('transport_speed', float('nan')):.3f}"
                    )
            log.append(row)
            print(
                f"step={step:5d} t={row['time']:6.1f}s nll={row['nll']:.4f} bpb={row['bpb']:.4f}"
                f" s/m/l={row['nll_short']:.3f}/{row['nll_mid']:.3f}/{row['nll_long']:.3f}"
                f" gain={row['ctx_gain']:+.4f} cod={row['codon_cos_gap']:+.3f}/{row['codon_dist_ratio']:.3f}"
                f" sink={row['sink_local']:.2f}/{row['sink_global']:.2f}{diag_str}",
                flush=True,
            )
            if wandb_run is not None:
                payload = {f"val/{k}": v for k, v in row.items() if isinstance(v, (int, float))}
                if "weight_reads" in row:
                    payload.update(row["weight_reads"])
                if "diagnostics" in row:
                    payload.update({f"usui/{k}": v for k, v in row["diagnostics"].items()})
                wandb_run.log(payload, step=step)
        if step == a.steps:
            break

        step_loss = 0.0
        for _ in range(a.grad_accum):
            toks, doc_ids, _ = train_loader.next_batch()
            inp, tgt = toks[:, :-1], toks[:, 1:]
            valid = (doc_ids >= 0) & (tgt != BOS_TOK)
            masks = make_doc_masks(doc_ids, a.window)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
                hidden = model.forward_hidden(inp, masks)
            loss = compute_loss(model, hidden, tgt, valid, a.loss, a.harmax_n, a.harmax_eps) / a.grad_accum
            loss.backward()
            step_loss += loss.item()
        loss_acc += step_loss
        loss_n += 1

        if a.fallback_grad_clip > 0 and fallback_params:
            torch.nn.utils.clip_grad_norm_(fallback_params, a.fallback_grad_clip)
        f = lr_factor(step, a.steps, a.warmup, a.schedule, a.cooldown, a.log_rho, a.final_ratio)
        for opt, peak in zip(opts, peaks):
            for g in opt.param_groups:
                g["lr"] = peak * f
            opt.step()
            opt.zero_grad(set_to_none=True)

        if a.log_every > 0 and (step + 1) % a.log_every == 0:
            mean_train = loss_acc / max(loss_n, 1)
            loss_acc, loss_n = 0.0, 0
            print(f"  train step={step+1:5d} loss={mean_train:.4f} lr_mult={f:.4f}", flush=True)
            if wandb_run is not None:
                wandb_run.log({"train/loss": mean_train, "train/lr_mult": f}, step=step + 1)

    if wandb_run is not None:
        wandb_run.finish()
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}, indent=2))
    return log


if __name__ == "__main__":
    main()
