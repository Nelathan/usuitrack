from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq

# LFM3 at bs16 sits near the 12 GB card's edge, where fragmentation decides a fit
# (docs/FACTS.md, LFM3 lane). Read at the first CUDA allocation, so set before it.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from usuitrack import Molegrad, StochasticAdamW, UsuiTrack
from usuitrack import frame as usuitrack_frame

if not __package__:
    # Run by path, which puts experiments/ on sys.path rather than the repo root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.lab_diagnostics import LabDiagnostics


DEFAULT_MODEL = "allenai/olmicro-275m-base"
DEFAULT_MODEL_REVISION = "04437a6ce781aa9fbd3063f74d372cf7e1999c06"
DEFAULT_SOURCE_HF_DATASET = "HuggingFaceFW/finepdfs_50BT-dclm_30BT-fineweb_edu_20BT-shuffled"
DEFAULT_FALLBACK_LR = 1e-4
DEFAULT_LORA_RANK = 44
DEFAULT_LORA_ALPHA = 44

ParamScope = Literal["full", "broad-no-embeddings", "matrices-no-embeddings"]
BatchingMode = Literal["eos_packed_no_mask", "synth_right_padded_no_mask", "synth_packed"]
DatasetFormat = Literal["auto", "synth", "profile_text", "text"]
SYNTH_DIVIDER = "\n---\n"
PROFILE_TEXT_DIVIDER = "\n\n---\n\n"
PACKED_BFD_WINDOW = 64


@dataclass(frozen=True)
class CudaMemoryReading:
    current_allocated: int
    peak_allocated: int
    current_reserved: int
    peak_reserved: int


class CudaMemorySensors:
    def __init__(self, device: torch.device):
        self.device = device
        self.readings: dict[str, CudaMemoryReading] = {}
        self.prior_peak_allocated = 0
        self.prior_peak_reserved = 0

    def start(self) -> None:
        torch.cuda.synchronize(self.device)
        self.prior_peak_allocated = torch.cuda.max_memory_allocated(self.device)
        self.prior_peak_reserved = torch.cuda.max_memory_reserved(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self._record("baseline")
        torch.cuda.reset_peak_memory_stats(self.device)

    def mark(self, name: str) -> None:
        torch.cuda.synchronize(self.device)
        self._record(name)
        torch.cuda.reset_peak_memory_stats(self.device)

    def _record(self, name: str) -> None:
        self.readings[name] = CudaMemoryReading(
            current_allocated=torch.cuda.memory_allocated(self.device),
            peak_allocated=torch.cuda.max_memory_allocated(self.device),
            current_reserved=torch.cuda.memory_reserved(self.device),
            peak_reserved=torch.cuda.max_memory_reserved(self.device),
        )


class BackwardMemoryTrace:
    """Buffer allocator readings around leaf post-accumulate hooks."""

    def __init__(self, device: torch.device):
        self.device = device
        self.active = False
        self.events: list[dict[str, Any]] = []
        self.handles = []

    def install_before(self, named_params: Sequence[tuple[str, torch.nn.Parameter]]) -> None:
        self._install(named_params, "before_prepare")

    def install_after(self, named_params: Sequence[tuple[str, torch.nn.Parameter]]) -> None:
        self._install(named_params, "after_prepare")

    def _install(self, named_params: Sequence[tuple[str, torch.nn.Parameter]], phase: str) -> None:
        for name, param in named_params:
            if not param.requires_grad:
                continue

            def record(completed: torch.Tensor, *, param_name=name, event_phase=phase) -> None:
                if self.active:
                    self._record(event_phase, param_name, completed)

            self.handles.append(param.register_post_accumulate_grad_hook(record))

    def start(self) -> None:
        self.events.clear()
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _record(self, phase: str, name: str, param: torch.Tensor) -> None:
        grad = param.grad
        if self.device.type == "cuda":
            current_allocated = torch.cuda.memory_allocated(self.device)
            peak_allocated = torch.cuda.max_memory_allocated(self.device)
            current_reserved = torch.cuda.memory_reserved(self.device)
        else:
            current_allocated = peak_allocated = current_reserved = 0
        self.events.append(
            {
                "index": len(self.events),
                "phase": phase,
                "name": name,
                "shape": list(param.shape),
                "param_bytes": param.numel() * param.element_size(),
                "grad_present": grad is not None,
                "grad_bytes": grad.numel() * grad.element_size() if grad is not None else 0,
                "current_allocated": current_allocated,
                "peak_allocated": peak_allocated,
                "current_reserved": current_reserved,
            }
        )

    def summary(self) -> dict[str, int | str]:
        if not self.events:
            return {
                "memory_trace_event_count": 0,
                "memory_trace_peak_current_allocated": 0,
                "memory_trace_peak_current_event": "none",
                "memory_trace_peak_cumulative_allocated": 0,
                "memory_trace_peak_cumulative_event": "none",
                "memory_trace_events": "[]",
            }
        peak_current = max(self.events, key=lambda event: int(event["current_allocated"]))
        peak_cumulative = max(self.events, key=lambda event: int(event["peak_allocated"]))

        def event_name(event: dict[str, Any]) -> str:
            return f'{event["index"]}:{event["phase"]}:{event["name"]}'

        return {
            "memory_trace_event_count": len(self.events),
            "memory_trace_peak_current_allocated": int(peak_current["current_allocated"]),
            "memory_trace_peak_current_event": event_name(peak_current),
            "memory_trace_peak_cumulative_allocated": int(peak_cumulative["peak_allocated"]),
            "memory_trace_peak_cumulative_event": event_name(peak_cumulative),
            "memory_trace_events": json.dumps(self.events, separators=(",", ":")),
        }


@torch.no_grad()
def tensor_global_norm(tensors) -> torch.Tensor:
    norm_sq = None
    for tensor in tensors:
        if tensor is None:
            continue
        norm = tensor.detach().float().norm()
        norm_sq = norm.square() if norm_sq is None else norm_sq + norm.square()
    if norm_sq is None:
        return torch.tensor(float("nan"))
    return norm_sq.sqrt()


@torch.no_grad()
def parameter_norm(params: list[torch.nn.Parameter]) -> torch.Tensor:
    return tensor_global_norm(params)


@torch.no_grad()
def gradient_norm(params: list[torch.nn.Parameter]) -> torch.Tensor:
    return tensor_global_norm([param.grad for param in params if param.grad is not None])


@torch.no_grad()
def gradient_norm_statistics(
    params: list[torch.nn.Parameter], extra_norms=()
) -> tuple[torch.Tensor, torch.Tensor]:
    norms = torch.stack(
        [param.grad.detach().float().norm() for param in params if param.grad is not None]
        + [norm.detach().float() for norm in extra_norms]
    )
    return norms.norm(), norms.median()


def scalar(value: float | int | torch.Tensor) -> float:
    if isinstance(value, (float, int)):
        return float(value)
    return float(value.detach().float().cpu())


def scalar_or_none(value: float | int | torch.Tensor | None) -> float | None:
    return scalar(value) if value is not None else None


def last_finite_scalar(values: list[float | int | torch.Tensor | None]) -> float:
    """Last non-NaN value, e.g. the last real basis refresh event rather than
    whatever step happened to be logged last (which is NaN on non-refresh steps).
    """

    for value in reversed(values):
        if value is None:
            continue
        number = scalar(value)
        if number == number:
            return number
    return float("nan")


def optimizer_state_bytes_by_category(optimizer: torch.optim.Optimizer) -> dict[str, int]:
    """Optimizer state bytes, split into UsuiTrack's matrix state and anything else."""

    totals = {"matrix": 0, "fallback": 0}
    for state in optimizer.state.values():
        state_bytes = sum(value.numel() * value.element_size() for value in state.values() if torch.is_tensor(value))
        totals["matrix" if "moment" in state else "fallback"] += state_bytes
    return {**totals, "total": totals["matrix"] + totals["fallback"]}


def pop_optimizer_diagnostics(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Drain UsuiTrack's telemetry for the interval since the last read.

    Accumulated every step and read here, so a logged point is the mean over the
    whole logging interval rather than a sample of one step -- smooth lines
    without an EMA laid over noise. Duck-typed: an optimizer without the method
    contributes nothing.
    """

    pop = getattr(optimizer, "pop_diagnostics", None)
    if pop is None:
        return {}
    # A `<read>/<role>` key is one series per role class; under `opt/` it would
    # bury the fleet reads, so each read keeps its own section.
    return {key if "/" in key else f"opt/{key}": value for key, value in pop().items()}


def matrix_role(name: str) -> str:
    """A matrix's role class for `<read>/<role>`: its name without the layer
    index and the path to the layers, so every layer's `q_proj` reads as one
    short class name."""

    return re.sub(r"\.\d+\.", ".", name, count=1).removesuffix(".weight").removeprefix("model.layers.")


def _gram_top_eigval(gram: torch.Tensor, steps: int = 30) -> torch.Tensor:
    """Largest eigenvalue of symmetric PSD `gram` (`W W^T` or `W^T W`): exact `eigvalsh`
    for small sides (`<= 64`) and `steps`-step Lanczos otherwise (~25x faster than SVD)."""

    side = gram.shape[0]
    if side <= 64:
        return torch.linalg.eigvalsh(gram)[-1]
    k = min(steps, side)
    q = torch.randn(side, device=gram.device, dtype=gram.dtype, generator=torch.Generator(gram.device).manual_seed(0))
    q = q / q.norm().clamp_min(1e-12)
    q_prev = torch.zeros_like(q)
    alphas, betas, beta = [], [], gram.new_zeros(())
    for i in range(k):
        z = gram @ q - beta * q_prev
        alpha = torch.dot(q, z)
        z = z - alpha * q
        alphas.append(alpha)
        if i + 1 < k:
            beta = z.norm()
            betas.append(beta)
            q_prev = q
            q = z / beta.clamp_min(1e-12)
    tridiag = torch.diag(torch.stack(alphas))
    if betas:
        off = torch.stack(betas)
        tridiag = tridiag + torch.diag(off, 1) + torch.diag(off, -1)
    return torch.linalg.eigvalsh(tridiag)[-1]


@torch.no_grad()
def measure_weight_reads(
    matrix_named: Sequence[tuple[str, torch.nn.Parameter]],
    init_norm_sq: Mapping[int, float],
) -> dict[str, float]:
    """Per-eval weight geometry over tracked 2D matrices, via shorter-side Gram matrices.

    Reports fleet `weights/{norm,norm_ratio,stable_rank,participation}` and per-role
    `stable_rank/<role>`, `participation/<role>`, and `norm_ratio/<role>`:
    - `stable_rank = ||W||_F^2 / (min(m, n) * sigma_max^2)` detects top-singular-value spikes.
    - `participation = (sum sigma_i^2)^2 / (min(m, n) * sum sigma_i^4)` measures bulk rank
      without SVD (`sum sigma_i^4 = ||W W^T||_F^2`), even when pretrained `sigma_max` spikes.
    - `norm_ratio = sqrt(sum ||W||_F^2 / sum ||W_0||_F^2)` tracks Frobenius norm drift vs init.
    """

    if not matrix_named:
        return {}
    roles: list[str] = []
    frob_sq_t: list[torch.Tensor] = []
    srank_t: list[torch.Tensor] = []
    pr_t: list[torch.Tensor] = []
    for name, param in matrix_named:
        w = param.detach().float()
        gram = w @ w.mT if w.shape[0] <= w.shape[1] else w.mT @ w
        side = gram.shape[0]
        frob_sq = gram.diagonal().sum()
        gram_frob_sq = gram.square().sum()
        sigma_sq = _gram_top_eigval(gram).clamp_min(1e-12)
        roles.append(matrix_role(name))
        frob_sq_t.append(frob_sq)
        srank_t.append((frob_sq / sigma_sq) / side)
        pr_t.append((frob_sq.square() / gram_frob_sq.clamp_min(1e-12)) / side)

    # One host transfer for all matrices.
    frob_vals = torch.stack(frob_sq_t).cpu().tolist()
    srank_vals = torch.stack(srank_t).cpu().tolist()
    pr_vals = torch.stack(pr_t).cpu().tolist()

    total_frob_sq = sum(frob_vals)
    total_init_sq = sum(init_norm_sq.get(id(param), 0.0) for _name, param in matrix_named)
    role_frob: dict[str, float] = {}
    role_init: dict[str, float] = {}
    role_srank: dict[str, list[float]] = {}
    role_pr: dict[str, list[float]] = {}
    for (_name, param), role, f2, sr, pr in zip(matrix_named, roles, frob_vals, srank_vals, pr_vals, strict=True):
        role_frob[role] = role_frob.get(role, 0.0) + f2
        role_init[role] = role_init.get(role, 0.0) + init_norm_sq.get(id(param), 0.0)
        role_srank.setdefault(role, []).append(sr)
        role_pr.setdefault(role, []).append(pr)

    metrics: dict[str, float] = {
        "weights/norm": math.sqrt(max(total_frob_sq, 0.0)),
        "weights/norm_ratio": math.sqrt(total_frob_sq / total_init_sq) if total_init_sq > 0 else float("nan"),
        "weights/stable_rank": sum(srank_vals) / len(srank_vals),
        "weights/participation": sum(pr_vals) / len(pr_vals),
    }
    for role in sorted(role_srank):
        metrics[f"stable_rank/{role}"] = sum(role_srank[role]) / len(role_srank[role])
        metrics[f"participation/{role}"] = sum(role_pr[role]) / len(role_pr[role])
        if role_init[role] > 0:
            metrics[f"norm_ratio/{role}"] = math.sqrt(role_frob[role] / role_init[role])
    return metrics


def parquet_table_to_texts(table, dataset_format: DatasetFormat = "auto") -> list[str]:
    names = set(table.column_names)
    if dataset_format == "auto":
        if {"query", "synthetic_reasoning", "synthetic_answer"}.issubset(names):
            dataset_format = "synth"
        elif {"profile", "text"}.issubset(names):
            dataset_format = "profile_text"
        elif "text" in names:
            dataset_format = "text"

    if dataset_format == "text" and "text" in names:
        return [text for text in table.column("text").to_pylist() if text]
    if dataset_format == "profile_text" and {"profile", "text"}.issubset(names):
        rows = zip(table.column("profile").to_pylist(), table.column("text").to_pylist())
        texts = []
        for profile, text in rows:
            if text:
                profile_text = str(profile).strip() if profile else ""
                body = str(text).strip()
                if profile_text and body:
                    texts.append(f"{profile_text}{PROFILE_TEXT_DIVIDER}{body}")
                elif body:
                    texts.append(body)
        return texts
    if dataset_format == "synth" and {"query", "synthetic_reasoning", "synthetic_answer"}.issubset(names):
        rows = zip(
            table.column("query").to_pylist(),
            table.column("synthetic_reasoning").to_pylist(),
            table.column("synthetic_answer").to_pylist(),
        )
        texts = []
        for query, reasoning, answer in rows:
            query_text = str(query) if query else ""
            body = "\n\n".join(str(part) for part in (reasoning, answer) if part)
            if query_text.strip() and body.strip():
                # Join with SYNTH_DIVIDER directly so multi-paragraph queries
                # (containing "\n\n") are not split mid-query by masked_prefix_and_body.
                texts.append(f"{query_text}{SYNTH_DIVIDER}{body}")
        return texts
    raise ValueError(f"Unsupported parquet schema/format, format={dataset_format}, columns={table.column_names}")


def parquet_texts(parquet_path: Path, limit: int, dataset_format: DatasetFormat = "auto", offset: int = 0) -> list[str]:
    pf = pq.ParquetFile(parquet_path)
    texts = []
    seen = 0
    for row_group in range(pf.num_row_groups):
        for text in parquet_table_to_texts(pf.read_row_group(row_group), dataset_format):
            if seen < offset:
                seen += 1
                continue
            texts.append(text)
            if len(texts) >= limit:
                return texts
    return texts


def synth_texts(data_dir: Path, split: str, limit: int) -> list[str]:
    shards = sorted(data_dir.glob("synth_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No SYNTH parquet shards found in {data_dir}")
    shard = shards[-1] if split == "val" else shards[0]
    return parquet_texts(shard, limit, "synth")


def hf_first_parquet_texts(repo_id: str, limit: int, dataset_format: DatasetFormat = "auto", offset: int = 0) -> tuple[list[str], str]:
    from huggingface_hub import hf_hub_download, list_repo_files

    parquets = sorted(path for path in list_repo_files(repo_id, repo_type="dataset") if path.endswith(".parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files found in Hugging Face dataset {repo_id}")
    first_parquet = parquets[0]
    local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=first_parquet)
    return parquet_texts(Path(local_path), limit, dataset_format, offset), first_parquet


def packed_text_limit(blocks: int, batch_size: int, seq_len: int) -> int:
    # SYNTH rows are often shorter than 1k tokens, so row count must scale with
    # requested token blocks. The packer still verifies enough real tokens exist.
    return max(blocks * batch_size, (blocks * batch_size * seq_len + 511) // 512, 16)


def load_model_and_tokenizer(model_name: str, revision: str | None, device: torch.device, activation_checkpointing: bool, attn_implementation: str):
    # Remote-code models run whatever the hub serves; a revision pins it.
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, trust_remote_code=True)
    model_kwargs = {}
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=True,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        **model_kwargs,
    )
    prepare_for_training(model, activation_checkpointing)
    model.to(device)
    return model, tokenizer


def prepare_for_training(model: torch.nn.Module, activation_checkpointing: bool) -> None:
    # from_pretrained returns eval mode, and HF decoder layers checkpoint only in
    # train mode; nothing else in either model reads it (attention dropout is 0.0).
    model.config.use_cache = False
    if activation_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()


def is_embedding_like_name(name: str) -> bool:
    lowered = name.lower()
    return any(part in lowered for part in ("embed", "embedding", "wte", "wpe", "lm_head"))


def select_trainable_named_params(model: torch.nn.Module, param_scope: ParamScope) -> tuple[list[tuple[str, torch.nn.Parameter]], dict[str, int]]:
    trainable = []
    stats = {
        "selected_tensors": 0,
        "selected_params": 0,
        "selected_matrix_tensors": 0,
        "selected_matrix_params": 0,
        "selected_fallback_tensors": 0,
        "selected_fallback_params": 0,
        "excluded_embedding_tensors": 0,
        "excluded_embedding_params": 0,
        "excluded_3d_tensors": 0,
        "excluded_3d_params": 0,
    }

    for name, param in model.named_parameters():
        if param_scope == "full":
            wants_param = True
        elif param_scope in {"broad-no-embeddings", "matrices-no-embeddings"}:
            is_embedding = is_embedding_like_name(name)
            wants_param = not is_embedding if param_scope == "broad-no-embeddings" else param.ndim == 2 and not is_embedding
            if is_embedding:
                stats["excluded_embedding_tensors"] += 1
                stats["excluded_embedding_params"] += param.numel()
            if param.ndim == 3 and not wants_param:
                stats["excluded_3d_tensors"] += 1
                stats["excluded_3d_params"] += param.numel()
        else:  # pragma: no cover - argparse constrains this
            raise ValueError(f"unknown param scope: {param_scope}")

        param.requires_grad_(wants_param)
        if not wants_param:
            continue
        trainable.append((name, param))
        stats["selected_tensors"] += 1
        stats["selected_params"] += param.numel()
        if param.ndim == 2:
            stats["selected_matrix_tensors"] += 1
            stats["selected_matrix_params"] += param.numel()
        else:
            stats["selected_fallback_tensors"] += 1
            stats["selected_fallback_params"] += param.numel()

    if not trainable:
        raise RuntimeError(f"No trainable parameters selected for param_scope={param_scope}")
    return trainable, stats


def select_trainable_params(model: torch.nn.Module, param_scope: ParamScope) -> tuple[list[torch.nn.Parameter], dict[str, int]]:
    trainable, stats = select_trainable_named_params(model, param_scope)
    return [param for _name, param in trainable], stats


def partition_usuitrack_params(
    named_params: Sequence[tuple[str, torch.nn.Parameter]],
) -> tuple[list[tuple[str, torch.nn.Parameter]], list[tuple[str, torch.nn.Parameter]]]:
    matrix = [(name, param) for name, param in named_params if param.ndim == 2]
    fallback = [(name, param) for name, param in named_params if param.ndim != 2]
    return matrix, fallback


def install_state_matched_lora(
    model: torch.nn.Module,
    param_scope: ParamScope,
    rank: int,
    alpha: int,
) -> tuple[list[tuple[str, torch.nn.Parameter]], list[tuple[str, torch.nn.Parameter]], dict[str, int]]:
    """Inject LoRA into exactly the matrices selected by the harness policy."""

    from peft import LoraConfig, inject_adapter_in_model

    selected_named, stats = select_trainable_named_params(model, param_scope)
    matrix_named, fallback_named = partition_usuitrack_params(selected_named)
    modules = dict(model.named_modules())
    target_modules = []
    expected_adapter_params = 0
    matrix_dtype = None
    for name, param in matrix_named:
        if not name.endswith(".weight"):
            raise RuntimeError(f"LoRA target is not a module weight: {name}")
        module_name = name.removesuffix(".weight")
        module = modules.get(module_name)
        if not isinstance(module, torch.nn.Linear):
            raise RuntimeError(f"LoRA requires every selected matrix to be an nn.Linear weight, got {name} on {type(module).__name__}")
        target_modules.append(module_name)
        expected_adapter_params += rank * (param.shape[0] + param.shape[1])
        if matrix_dtype is None:
            matrix_dtype = param.dtype
        elif param.dtype != matrix_dtype:
            raise RuntimeError(f"LoRA matrix targets must share one dtype, got {matrix_dtype} and {param.dtype}")
    if not target_modules:
        raise RuntimeError(f"No matrix modules selected for LoRA with param_scope={param_scope}")

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=target_modules,
        bias="none",
        init_lora_weights=True,
    )
    inject_adapter_in_model(config, model)

    adapter_named = [(name, param) for name, param in model.named_parameters() if ".lora_A." in name or ".lora_B." in name]
    if len(adapter_named) != 2 * len(matrix_named):
        raise RuntimeError(f"LoRA injected {len(adapter_named)} adapter tensors for {len(matrix_named)} target matrices")
    if sum(param.numel() for _name, param in adapter_named) != expected_adapter_params:
        raise RuntimeError("LoRA adapter parameter count does not match the selected matrix shapes")
    if any(param.dtype != matrix_dtype for _name, param in adapter_named):
        raise RuntimeError(f"LoRA adapters must remain in the model dtype {matrix_dtype}")

    for _name, param in fallback_named:
        param.requires_grad_(True)
    fallback_ids = {id(param) for _name, param in fallback_named}
    adapter_ids = {id(param) for _name, param in adapter_named}
    unexpected = [name for name, param in model.named_parameters() if param.requires_grad and id(param) not in adapter_ids and id(param) not in fallback_ids]
    if unexpected:
        raise RuntimeError(f"LoRA left unexpected base parameters trainable: {unexpected[:4]}")
    return adapter_named, fallback_named, stats


def validate_lora_optimizer_state_dtype(optimizer: torch.optim.Optimizer, dtype: torch.dtype) -> None:
    for state in optimizer.state.values():
        for key in ("exp_avg", "exp_avg_sq"):
            value = state.get(key)
            if value is not None and value.dtype != dtype:
                raise RuntimeError(f"LoRA AdamW {key} must use {dtype}, got {value.dtype}")


def build_usuitrack_param_groups(
    named_params: list[tuple[str, torch.nn.Parameter]],
    rank_fraction: float,
) -> tuple[list[dict], dict[str, int]]:
    """One group on the release's side, the input side of every matrix."""

    if rank_fraction <= 0:
        raise ValueError(f"rank_fraction must be positive, got {rank_fraction}")
    ranks = [usuitrack_frame.rank(param.shape, rank_fraction) for _name, param in named_params if param.ndim == 2]
    stats = {"effective_rank_min": min(ranks, default=0), "effective_rank_max": max(ranks, default=0)}
    return [{"params": [param for _name, param in named_params], "rank_fraction": rank_fraction}], stats


def make_packed_batches(tokenizer, texts: list[str], device: torch.device, batch_size: int, seq_len: int, min_batches: int):
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise RuntimeError("tokenizer must define eos_token_id for packed no-mask LM batches")
    stream: list[int] = []
    needed = max(min_batches, 1) * batch_size * seq_len
    for text in texts:
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not token_ids:
            continue
        stream.extend(token_ids)
        stream.append(eos_token_id)
        if len(stream) >= needed:
            break
    if len(stream) < needed:
        raise RuntimeError(f"not enough real tokens to build packed batches: need {needed}, got {len(stream)}")
    tokens = torch.tensor(stream[:needed], dtype=torch.long).view(max(min_batches, 1), batch_size, seq_len).to(device)
    return [{"input_ids": batch, "labels": batch.clone()} for batch in tokens]


def synth_masked_examples(texts: list[str]) -> list[tuple[str, str]]:
    examples = []
    for text in texts:
        prefix, body = masked_prefix_and_body(text)
        if prefix is None or body is None:
            continue
        examples.append((f"{prefix}{body}", prefix))
    return examples


def masked_prefix_and_body(text: str) -> tuple[str | None, str | None]:
    if PROFILE_TEXT_DIVIDER in text:
        query, separator, body = text.partition(PROFILE_TEXT_DIVIDER)
        divider = PROFILE_TEXT_DIVIDER
    elif SYNTH_DIVIDER in text:
        query, separator, body = text.partition(SYNTH_DIVIDER)
        divider = SYNTH_DIVIDER
    else:
        query, separator, body = text.partition("\n\n")
        divider = SYNTH_DIVIDER
    if not separator or not query.strip() or not body.strip():
        return None, None
    return f"{query}{divider}", body


@torch.no_grad()
def print_final_eval_sample(model, tokenizer, val_texts: list[str], args) -> None:
    if not args.final_sample:
        return
    if args.target_hf_dataset and args.target_format != "synth" and not args.allow_dirty_final_sample:
        print("final_sample_skipped=target_hf_dataset_requires_explicit_allow_dirty_final_sample")
        return
    if not val_texts:
        print("final_sample_skipped=no_val_texts")
        return

    prompt = None
    for offset in range(len(val_texts)):
        candidate_prompt, _body = masked_prefix_and_body(val_texts[(args.final_sample_row + offset) % len(val_texts)])
        if candidate_prompt:
            prompt = candidate_prompt
            break
    if prompt is None:
        print("final_sample_skipped=no_masked_eval_prompt")
        return

    generator = getattr(model, "_orig_mod", model)
    was_training = generator.training
    generator.eval()
    try:
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if tokenizer.bos_token_id is not None:
            bos = torch.tensor([[tokenizer.bos_token_id]], dtype=prompt_ids.dtype)
            prompt_ids = torch.cat([bos, prompt_ids], dim=1)
        if prompt_ids.shape[1] >= args.final_sample_max_seq_len:
            prompt_ids = prompt_ids[:, : args.final_sample_max_seq_len - 1]
        prompt_ids = prompt_ids.to(next(generator.parameters()).device)
        max_new_tokens = max(1, args.final_sample_max_seq_len - int(prompt_ids.shape[1]))
        output_ids = generator.generate(
            input_ids=prompt_ids,
            do_sample=True,
            temperature=args.final_sample_temperature,
            top_k=args.final_sample_top_k,
            top_p=args.final_sample_top_p,
            repetition_penalty=args.final_sample_repetition_penalty,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )[0]
        prompt_text = tokenizer.decode(prompt_ids[0], skip_special_tokens=True)
        completion_text = tokenizer.decode(output_ids[prompt_ids.shape[1] :], skip_special_tokens=True)
        print("final_sample_prompt_begin")
        print(prompt_text)
        print("final_sample_prompt_end")
        print("final_sample_completion_begin")
        print(completion_text)
        print("final_sample_completion_end")
    finally:
        if was_training:
            generator.train()


def full_lm_examples(texts: list[str]) -> list[tuple[str, str]]:
    return [(text, "") for text in texts if text]


def make_right_padded_batches(
    tokenizer,
    examples: list[tuple[str, str]],
    device: torch.device,
    batch_size: int,
    seq_len: int,
    min_batches: int,
):
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id
    if eos_token_id is None or pad_token_id is None:
        raise RuntimeError("tokenizer must define eos_token_id and pad_token_id or eos fallback for right-padded LM batches")

    rows = []
    needed_rows = max(min_batches, 1) * batch_size
    bos_token_id = tokenizer.bos_token_id
    for text, masked_prefix in examples:
        text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not text_ids:
            continue
        prefix_ids = tokenizer(masked_prefix, add_special_tokens=False)["input_ids"] if masked_prefix else []
        input_ids = ([bos_token_id] if bos_token_id is not None else []) + text_ids + [eos_token_id]
        labels = input_ids.copy()
        masked_until = (1 if bos_token_id is not None else 0) + min(len(prefix_ids), len(text_ids))
        labels[:masked_until] = [-100] * masked_until
        if len(input_ids) > seq_len:
            input_ids = input_ids[:seq_len]
            labels = labels[:seq_len]
        if not any(label != -100 for label in labels):
            continue
        real_len = len(input_ids)
        padding = seq_len - real_len
        if padding > 0:
            input_ids.extend([pad_token_id] * padding)
            labels.extend([-100] * padding)
        rows.append((input_ids, labels, real_len))
        if len(rows) >= needed_rows:
            break

    if len(rows) < needed_rows:
        raise RuntimeError(f"not enough usable examples to build right-padded batches: need {needed_rows}, got {len(rows)}")

    num_batches = max(min_batches, 1)
    input_tensor = torch.tensor([row[0] for row in rows], dtype=torch.long).view(num_batches, batch_size, seq_len).to(device)
    label_tensor = torch.tensor([row[1] for row in rows], dtype=torch.long).view(num_batches, batch_size, seq_len).to(device)
    real_counts = [sum(row[2] for row in rows[i * batch_size : (i + 1) * batch_size]) for i in range(num_batches)]
    return [
        {"input_ids": input_batch, "labels": label_batch, "real_tokens": real_tokens, "num_docs": batch_size}
        for input_batch, label_batch, real_tokens in zip(input_tensor, label_tensor, real_counts, strict=True)
    ]


def make_synth_packed_batches(
    tokenizer,
    examples: list[tuple[str, str]],
    device: torch.device,
    batch_size: int,
    seq_len: int,
    min_batches: int,
    grad_accum_steps: int = 1,
    window: int = PACKED_BFD_WINDOW,
) -> list[dict[str, Any]]:
    """Pack documents into `(1, micro_tokens)` sequences via order-preserving online
    best-fit packing (`window` open bins, FIFO emission) with explicit document
    boundaries (`position_ids`, `cu_seqlens`) and boundary label masking."""

    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id
    if eos_token_id is None or pad_token_id is None:
        raise RuntimeError("tokenizer must define eos_token_id and pad_token_id or eos fallback for packed batches")
    if grad_accum_steps <= 0 or (batch_size * seq_len) % grad_accum_steps:
        raise ValueError(f"grad_accum_steps ({grad_accum_steps}) must divide batch_size * seq_len ({batch_size * seq_len})")
    if window <= 0:
        raise ValueError(f"packing window must be positive, got {window}")

    micro_tokens = (batch_size * seq_len) // grad_accum_steps
    needed_micro_batches = max(min_batches, 1) * grad_accum_steps
    bos_token_id = tokenizer.bos_token_id

    open_bins: list[dict[str, Any]] = []
    completed_bins: list[dict[str, Any]] = []

    def new_bin(doc_ids: list[int], doc_labels: list[int]) -> dict[str, Any]:
        return {
            "input_ids": list(doc_ids),
            "labels": list(doc_labels),
            "doc_lengths": [len(doc_ids)],
            "remaining": micro_tokens - len(doc_ids),
        }

    for text, masked_prefix in examples:
        text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not text_ids:
            continue
        prefix_ids = tokenizer(masked_prefix, add_special_tokens=False)["input_ids"] if masked_prefix else []
        doc_ids = ([bos_token_id] if bos_token_id is not None else []) + text_ids + [eos_token_id]
        doc_labels = doc_ids.copy()
        # Always mask each packed document's first token so causal shift never
        # supervises the previous document's EOS predicting the next document's start.
        masked_until = max((1 if bos_token_id is not None else 0) + min(len(prefix_ids), len(text_ids)), 1)
        doc_labels[:masked_until] = [-100] * masked_until
        if len(doc_ids) > micro_tokens:
            doc_ids = doc_ids[:micro_tokens]
            doc_labels = doc_labels[:micro_tokens]
        if not any(label != -100 for label in doc_labels):
            continue

        doc_len = len(doc_ids)
        best_idx = -1
        best_slack = micro_tokens + 1
        for idx, candidate in enumerate(open_bins):
            slack = candidate["remaining"] - doc_len
            if 0 <= slack < best_slack:
                best_idx = idx
                best_slack = slack
                if slack == 0:
                    break
        if best_idx >= 0:
            chosen = open_bins[best_idx]
            chosen["input_ids"].extend(doc_ids)
            chosen["labels"].extend(doc_labels)
            chosen["doc_lengths"].append(doc_len)
            chosen["remaining"] -= doc_len
        else:
            if len(open_bins) >= window:
                completed_bins.append(open_bins.pop(0))
                if len(completed_bins) >= needed_micro_batches:
                    break
            open_bins.append(new_bin(doc_ids, doc_labels))

        while open_bins and open_bins[0]["remaining"] == 0:
            completed_bins.append(open_bins.pop(0))
            if len(completed_bins) >= needed_micro_batches:
                break
        if len(completed_bins) >= needed_micro_batches:
            break

    while len(completed_bins) < needed_micro_batches and open_bins:
        completed_bins.append(open_bins.pop(0))

    if len(completed_bins) < needed_micro_batches:
        raise RuntimeError(
            f"not enough usable examples to build synth_packed batches: need {needed_micro_batches} micro-batches, got {len(completed_bins)}"
        )

    finalized: list[dict[str, Any]] = []
    for entry in completed_bins[:needed_micro_batches]:
        input_ids = entry["input_ids"]
        labels = entry["labels"]
        doc_lengths = entry["doc_lengths"]
        real_tokens = len(input_ids)
        position_ids: list[int] = []
        cu_seqlens = [0]
        for length in doc_lengths:
            position_ids.extend(range(length))
            cu_seqlens.append(cu_seqlens[-1] + length)
        pad_len = micro_tokens - real_tokens
        if pad_len > 0:
            # Isolate tail padding as its own dummy document so neither attention
            # nor linear-attention/conv state mixes padding with the last real doc.
            input_ids.extend([pad_token_id] * pad_len)
            labels.extend([-100] * pad_len)
            position_ids.extend(range(pad_len))
            cu_seqlens.append(micro_tokens)
        finalized.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "position_ids": position_ids,
                "cu_seqlens": cu_seqlens,
                "real_tokens": real_tokens,
                "num_docs": len(doc_lengths),
            }
        )

    batches: list[dict[str, Any]] = []
    for start in range(0, needed_micro_batches, grad_accum_steps):
        group = finalized[start : start + grad_accum_steps]
        batches.append(
            {
                "input_ids": torch.tensor([mb["input_ids"] for mb in group], dtype=torch.long, device=device),
                "labels": torch.tensor([mb["labels"] for mb in group], dtype=torch.long, device=device),
                "position_ids": torch.tensor([mb["position_ids"] for mb in group], dtype=torch.long, device=device),
                "cu_seqlens": tuple(torch.tensor(mb["cu_seqlens"], dtype=torch.long, device=device) for mb in group),
                "cu_seqlens_cpu": tuple(torch.tensor(mb["cu_seqlens"], dtype=torch.long, device="cpu") for mb in group),
                "real_tokens": sum(mb["real_tokens"] for mb in group),
                "num_docs": sum(mb["num_docs"] for mb in group),
            }
        )
    return batches


def make_batches(
    tokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int,
    seq_len: int,
    min_batches: int,
    batching: BatchingMode,
    stream: Literal["synth", "source"],
    grad_accum_steps: int = 1,
):
    if batching == "eos_packed_no_mask":
        return make_packed_batches(tokenizer, texts, device, batch_size, seq_len, min_batches)
    if batching == "synth_right_padded_no_mask":
        examples = synth_masked_examples(texts) if stream == "synth" else full_lm_examples(texts)
        return make_right_padded_batches(tokenizer, examples, device, batch_size, seq_len, min_batches)
    if batching == "synth_packed":
        examples = synth_masked_examples(texts) if stream == "synth" else full_lm_examples(texts)
        return make_synth_packed_batches(tokenizer, examples, device, batch_size, seq_len, min_batches, grad_accum_steps=grad_accum_steps)
    raise ValueError(f"unknown batching mode: {batching}")


def split_micro_batches(batch: Mapping[str, Any], grad_accum_steps: int) -> list[dict[str, Any]]:
    if "cu_seqlens" in batch:
        if len(batch["cu_seqlens"]) != grad_accum_steps:
            raise ValueError(f"packed batch holds {len(batch['cu_seqlens'])} micro-batches, expected {grad_accum_steps}")
        return [
            {
                "input_ids": batch["input_ids"][idx : idx + 1],
                "labels": batch["labels"][idx : idx + 1],
                "position_ids": batch["position_ids"][idx : idx + 1],
                "cu_seqlens": batch["cu_seqlens"][idx],
                "cu_seqlens_cpu": batch["cu_seqlens_cpu"][idx],
            }
            for idx in range(grad_accum_steps)
        ]
    tensor_keys = [key for key, value in batch.items() if torch.is_tensor(value)]
    return [dict(zip(tensor_keys, rows)) for rows in zip(*(batch[key].chunk(grad_accum_steps) for key in tensor_keys))]


def batch_tokens(batch: Mapping[str, Any]) -> int:
    return int(batch["input_ids"].numel())


def batch_supervised_tokens(batch: Mapping[str, Any]) -> int:
    return int((batch["labels"] != -100).sum().item())


def batch_real_tokens(batch: Mapping[str, Any]) -> int:
    if "real_tokens" in batch:
        return int(batch["real_tokens"])
    return batch_tokens(batch)


def batch_doc_count(batch: Mapping[str, Any]) -> int:
    if "num_docs" in batch:
        return int(batch["num_docs"])
    return int(batch["input_ids"].shape[0])


def install_packed_isolation(model: torch.nn.Module, batching: BatchingMode) -> None:
    """Install verified zero-leakage packed-document isolation on supported models.

    Strictly harness-side: patches only the loaded model instance (never `usuitrack/`
    or HF's cache) and fails loudly on any architecture without verified isolation.
    """

    if batching != "synth_packed":
        return
    base = getattr(model, "model", None)
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if base is None:
        raise RuntimeError("--batching synth_packed requires a causal LM with a .model module")

    if model_type == "lfm3" and type(base).__name__ == "Lfm3Model":
        # LFM3 natively isolates packed docs across Lfm3ShortConv (via restarting
        # position_ids -> seq_idx) and attention; flex_attention keeps attention
        # sparse O(sum L_i^2) instead of a dense 4D [1, 1, T, T] SDPA mask.
        if getattr(model.config, "_attn_implementation", None) != "flex_attention":
            model.set_attn_implementation("flex_attention")
        setattr(base, "_usuitrack_packed_backend", "lfm3")
        return

    if model_type == "olmicro" and type(base).__name__ == "OlmicroModel":
        from torch.nn.attention.flex_attention import BlockMask, flex_attention
        from transformers.modeling_outputs import BaseModelOutputWithPast

        compiled_flex_attention = torch.compile(flex_attention)

        for layer_idx, layer in enumerate(base.layers):
            layer_type = base.config.layer_types[layer_idx]
            if layer_type == "linear_attention":
                gdn = layer.linear_attn
                if (
                    gdn.q_conv1d.__class__.__name__ != "ShortConvolution"
                    or getattr(gdn.chunk_gated_delta_rule, "__name__", "") != "chunk_gated_delta_rule"
                ):
                    raise RuntimeError(
                        "--batching synth_packed on Olmicro requires flash-linear-attention (fla) ShortConvolution and chunk_gated_delta_rule"
                    )
                orig_gdn_forward = gdn.forward

                def make_gdn_forward(orig):
                    def packed_gdn_forward(
                        self,
                        hidden_states: torch.Tensor,
                        cache_params=None,
                        attention_mask: torch.Tensor | None = None,
                        cu_seqlens: torch.Tensor | None = None,
                        cu_seqlens_cpu: torch.Tensor | None = None,
                        **kwargs,
                    ) -> torch.Tensor:
                        if cu_seqlens is None:
                            return orig(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
                        if cache_params is not None:
                            raise RuntimeError("Packed OlmicroGatedDeltaNet does not support caching")
                        batch_size, seq_len, _ = hidden_states.shape
                        if batch_size != 1:
                            raise RuntimeError(f"Packed OlmicroGatedDeltaNet requires batch_size=1, got {batch_size}")
                        q = self.q_proj(hidden_states)
                        k = self.k_proj(hidden_states)
                        v = self.v_proj(hidden_states)
                        q, _ = self.q_conv1d(q, cache=None, use_precomputed=False, output_final_state=False, cu_seqlens=cu_seqlens)
                        k, _ = self.k_conv1d(k, cache=None, use_precomputed=False, output_final_state=False, cu_seqlens=cu_seqlens)
                        v, _ = self.v_conv1d(v, cache=None, use_precomputed=False, output_final_state=False, cu_seqlens=cu_seqlens)
                        q = q.view(batch_size, seq_len, -1, self.head_k_dim)
                        k = k.view(batch_size, seq_len, -1, self.head_k_dim)
                        v = v.view(batch_size, seq_len, -1, self.head_v_dim)
                        if self.num_v_heads > self.num_k_heads:
                            expand_ratio = self.num_v_heads // self.num_k_heads
                            q = q.repeat_interleave(expand_ratio, dim=2)
                            k = k.repeat_interleave(expand_ratio, dim=2)
                        beta = self.b_proj(hidden_states).sigmoid()
                        if self.allow_neg_eigval:
                            beta = beta * 2.0
                        g = -self.A_log.float().exp() * torch.nn.functional.softplus(self.a_proj(hidden_states).float() + self.dt_bias)
                        output, _ = self.chunk_gated_delta_rule(
                            q,
                            k,
                            v,
                            g=g,
                            beta=beta,
                            initial_state=None,
                            output_final_state=False,
                            use_qk_l2norm_in_kernel=True,
                            cu_seqlens=cu_seqlens,
                            cu_seqlens_cpu=cu_seqlens_cpu,
                        )
                        gate = self.g_proj(hidden_states)
                        output = self.o_norm(output.reshape(-1, self.head_v_dim), gate.reshape(-1, self.head_v_dim))
                        return self.o_proj(output.reshape(batch_size, seq_len, -1))

                    return packed_gdn_forward

                gdn.forward = types.MethodType(make_gdn_forward(orig_gdn_forward), gdn)

                orig_layer_forward = layer.forward

                def make_linear_layer_forward(orig):
                    def packed_linear_layer_forward(
                        self,
                        hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor | None = None,
                        position_ids: torch.LongTensor | None = None,
                        past_key_values=None,
                        use_cache: bool | None = False,
                        position_embeddings=None,
                        output_attentions: bool | None = False,
                        cu_seqlens: torch.Tensor | None = None,
                        cu_seqlens_cpu: torch.Tensor | None = None,
                        **kwargs,
                    ) -> torch.Tensor:
                        if cu_seqlens is None:
                            return orig(
                                hidden_states,
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                                past_key_values=past_key_values,
                                use_cache=use_cache,
                                position_embeddings=position_embeddings,
                                output_attentions=output_attentions,
                                **kwargs,
                            )
                        residual = hidden_states
                        hidden_states = self.input_layernorm(hidden_states)
                        hidden_states = self.linear_attn(
                            hidden_states=hidden_states,
                            cache_params=past_key_values,
                            attention_mask=attention_mask,
                            cu_seqlens=cu_seqlens,
                            cu_seqlens_cpu=cu_seqlens_cpu,
                        )
                        hidden_states = self.post_attention_layernorm(hidden_states)
                        hidden_states = residual + hidden_states

                        residual = hidden_states
                        hidden_states = self.ffn_layernorm(hidden_states)
                        hidden_states = self.mlp(hidden_states)
                        hidden_states = self.post_feedforward_layernorm(hidden_states)
                        return residual + hidden_states

                    return packed_linear_layer_forward

                layer.forward = types.MethodType(make_linear_layer_forward(orig_layer_forward), layer)

            elif layer_type == "full_attention":
                attn = layer.self_attn
                orig_attn_forward = attn.forward

                def make_attn_forward(orig):
                    def packed_attn_forward(
                        self,
                        hidden_states: torch.Tensor,
                        position_embeddings,
                        attention_mask,
                        past_key_values=None,
                        **kwargs,
                    ):
                        if not isinstance(attention_mask, BlockMask):
                            return orig(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
                        if past_key_values is not None:
                            raise RuntimeError("Packed OlmicroAttention does not support caching")
                        input_shape = hidden_states.shape[:-1]
                        hidden_shape = (*input_shape, -1, self.head_dim)
                        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                        flex_fn = flex_attention if torch.compiler.is_compiling() else compiled_flex_attention
                        attn_output = flex_fn(
                            query_states,
                            key_states,
                            value_states,
                            block_mask=attention_mask,
                            scale=self.scaling,
                            enable_gqa=self.num_key_value_groups > 1,
                        ).transpose(1, 2)
                        if hasattr(self, "attn_gate"):
                            gate = torch.sigmoid(self.attn_gate(hidden_states).float()).to(attn_output.dtype)
                            attn_output = attn_output.reshape(*input_shape, -1) * gate
                        else:
                            attn_output = attn_output.reshape(*input_shape, -1)
                        return self.o_proj(attn_output.contiguous()), None

                    return packed_attn_forward

                attn.forward = types.MethodType(make_attn_forward(orig_attn_forward), attn)
            else:
                raise RuntimeError(f"Unsupported Olmicro layer_type for synth_packed: {layer_type!r}")

        orig_base_forward = base.forward

        def packed_base_forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values=None,
            inputs_embeds: torch.FloatTensor | None = None,
            use_cache: bool | None = None,
            cu_seqlens: torch.Tensor | None = None,
            cu_seqlens_cpu: torch.Tensor | None = None,
            block_mask=None,
            **kwargs,
        ):
            if cu_seqlens is None:
                return orig_base_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **kwargs,
                )
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            hidden_states = self.embed_norm(inputs_embeds * self.config.embed_scale)
            for idx, decoder_layer in enumerate(self.layers):
                if self.config.layer_types[idx] == "linear_attention":
                    hidden_states = decoder_layer(
                        hidden_states,
                        position_embeddings=None,
                        attention_mask=None,
                        position_ids=position_ids,
                        past_key_values=None,
                        use_cache=False,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_cpu=cu_seqlens_cpu,
                    )
                else:
                    hidden_states = decoder_layer(
                        hidden_states,
                        position_embeddings=None,
                        attention_mask=block_mask,
                        position_ids=position_ids,
                        past_key_values=None,
                        use_cache=False,
                    )
            hidden_states = self.norm(hidden_states)
            return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=None)

        base.forward = types.MethodType(packed_base_forward, base)
        setattr(base, "_usuitrack_packed_backend", "olmicro")
        return

    raise RuntimeError(
        f"--batching synth_packed requires verified zero-leakage document isolation "
        f"(implemented for OlmicroModel and Lfm3Model); got model_type={model_type!r}, base={type(base).__name__}"
    )


_COMPILED_DOC_BLOCK_MASK = None


def _build_doc_block_mask(doc_ids: torch.Tensor):
    """Build a sparse doc-causal `BlockMask` via `torch.compile(create_block_mask)`.

    Eager `create_block_mask` materializes a dense `[T, T]` grid (~2.5 GiB at T=16384);
    the compiled builder fuses the block reduction (~0.3 ms, <1 MiB).
    """

    global _COMPILED_DOC_BLOCK_MASK
    if _COMPILED_DOC_BLOCK_MASK is None:
        from torch.nn.attention.flex_attention import create_block_mask

        @torch.compile
        def build(ids: torch.Tensor):
            seq_len = ids.shape[0]
            return create_block_mask(
                lambda _b, _h, q_idx, kv_idx: (q_idx >= kv_idx) & (ids[q_idx] == ids[kv_idx]),
                B=None,
                H=None,
                Q_LEN=seq_len,
                KV_LEN=seq_len,
                device=ids.device,
            )

        _COMPILED_DOC_BLOCK_MASK = build
    return _COMPILED_DOC_BLOCK_MASK(doc_ids)


def _packed_base_forward(base, batch: Mapping[str, Any]):
    backend = getattr(base, "_usuitrack_packed_backend", None)
    if backend == "olmicro":
        input_ids = batch["input_ids"]
        position_ids = batch["position_ids"]
        cu_seqlens = batch["cu_seqlens"]
        cu_seqlens_cpu = batch["cu_seqlens_cpu"]
        torch._dynamo.maybe_mark_dynamic(cu_seqlens, 0)
        torch._dynamo.maybe_mark_dynamic(cu_seqlens_cpu, 0)
        doc_ids = (position_ids[0] == 0).cumsum(dim=0, dtype=torch.int32) - 1
        block_mask = _build_doc_block_mask(doc_ids)
        return base(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=False,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            block_mask=block_mask,
        )
    if backend == "lfm3":
        return base(
            input_ids=batch["input_ids"],
            position_ids=batch["position_ids"],
            attention_mask=None,
            use_cache=False,
        )
    raise RuntimeError(
        "Packed batch passed to a model without verified packed isolation; call install_packed_isolation() first."
    )


def _inner_causal_lm_modules(model):
    inner = getattr(model, "_orig_mod", model)
    base = getattr(inner, "model", None)
    lm_head = getattr(inner, "lm_head", None)
    if base is None or lm_head is None:
        raise RuntimeError("CCE LM loss requires a causal LM with .model and .lm_head modules")
    return base, lm_head


def cce_causal_lm_loss(model, batch: Mapping[str, Any], reduction: str = "mean") -> torch.Tensor:
    from cut_cross_entropy import linear_cross_entropy

    base, lm_head = _inner_causal_lm_modules(model)
    if "cu_seqlens" in batch:
        outputs = _packed_base_forward(base, batch)
    else:
        outputs = base(
            input_ids=batch["input_ids"],
            use_cache=False,
        )
    return linear_cross_entropy(outputs.last_hidden_state, lm_head.weight, batch.get("labels", batch["input_ids"]), ignore_index=-100, shift=True, reduction=reduction)


@torch.no_grad()
def evaluate_loss(model, batches) -> float:
    """Mean of per-batch token-mean losses across `batches`."""

    was_training = model.training
    model.eval()
    try:
        losses = []
        for batch in batches:
            if "cu_seqlens" in batch:
                supervised = (batch["labels"][:, 1:] != -100).sum()
                total_loss = sum(
                    cce_causal_lm_loss(model, micro_batch, reduction="sum").float()
                    for micro_batch in split_micro_batches(batch, len(batch["cu_seqlens"]))
                )
                losses.append(total_loss / supervised)
            else:
                losses.append(cce_causal_lm_loss(model, batch, reduction="mean").float())
        return float(torch.stack(losses).mean().cpu())
    finally:
        if was_training:
            model.train()


def train_step(
    model,
    optimizer: torch.optim.Optimizer,
    trainable: list[torch.nn.Parameter],
    batches,
    start_index: int,
    grad_accum_steps: int,
    collect_norms: bool,
    fallback_optimizer: torch.optim.Optimizer | None = None,
    fallback_params: Sequence[torch.nn.Parameter] = (),
    collect_memory: bool = False,
    backward_memory_trace: BackwardMemoryTrace | None = None,
    global_clip_params: Sequence[torch.nn.Parameter] = (),
    global_clip_norm: float | None = None,
    molegrad: Molegrad | None = None,
) -> dict[str, float | torch.Tensor | None]:
    optimizer.zero_grad(set_to_none=True)
    if fallback_optimizer is not None:
        fallback_optimizer.zero_grad(set_to_none=True)
    sensors = CudaMemorySensors(trainable[0].device) if collect_memory and trainable and trainable[0].is_cuda else None
    if sensors is not None:
        sensors.start()
    losses = []
    batch = batches[start_index % len(batches)]
    # Every supervised token of the step weighs the same, whichever micro-batch holds it.
    supervised = (batch["labels"][:, 1:] != -100).sum()
    micro_batches = split_micro_batches(batch, grad_accum_steps)
    for offset, micro_batch in enumerate(micro_batches):
        loss = cce_causal_lm_loss(model, micro_batch, reduction="sum") / supervised
        if sensors is not None and offset == grad_accum_steps - 1:
            sensors.mark("forward")
        if backward_memory_trace is not None and offset == grad_accum_steps - 1:
            backward_memory_trace.start()
        loss.backward()
        if backward_memory_trace is not None and offset == grad_accum_steps - 1:
            backward_memory_trace.stop()
        if sensors is not None and offset == grad_accum_steps - 1:
            sensors.mark("backward")
        losses.append(loss.detach().float())
    if molegrad is not None:
        # Early, so the gradient-norm read below sees the pending raw norms.
        molegrad.prepare()
    if collect_norms:
        # Under release_matrix_grads the matrix gradients are already freed; their
        # raw norms wait in the optimizer's pending work until step().
        pending = getattr(optimizer, "_pending", {})
        released_grad_norms = tuple(prepared.raw_norm for prepared in pending.values())
        grad_norm, grad_norm_median_tensor = gradient_norm_statistics(
            trainable, released_grad_norms
        )
    else:
        grad_norm = float("nan")
        grad_norm_median_tensor = float("nan")
    if global_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(global_clip_params, global_clip_norm)
    param_norm = parameter_norm(trainable) if collect_norms else float("nan")
    optimizer.step()
    if fallback_optimizer is not None:
        fallback_optimizer.step()
        for param in fallback_params:
            param.grad = None
    if sensors is not None:
        sensors.mark("optimizer")
    result = {
        "loss": torch.stack(losses).sum(),
        "grad_norm": grad_norm,
        "grad_norm_median_tensor": grad_norm_median_tensor,
        "param_norm": param_norm,
    }
    if sensors is not None:
        for phase, reading in sensors.readings.items():
            result[f"memory_{phase}_current_allocated"] = reading.current_allocated
            result[f"memory_{phase}_peak_allocated"] = reading.peak_allocated
            result[f"memory_{phase}_current_reserved"] = reading.current_reserved
            result[f"memory_{phase}_peak_reserved"] = reading.peak_reserved
        result["_memory_prior_peak_allocated"] = sensors.prior_peak_allocated
        result["_memory_prior_peak_reserved"] = sensors.prior_peak_reserved
    return result


def wandb_log(wandb_run: Any | None, data: Mapping[str, float | int | str | None], step: int) -> None:
    if wandb_run is not None:
        # ``None`` means this run does not define the metric (for example source
        # validation without a retention corpus). Keep it absent: NaN is reserved
        # for a numeric result that actually became non-finite.
        wandb_run.log({key: value for key, value in data.items() if value is not None}, step=step)


def optimizer_base_lrs(optimizer: torch.optim.Optimizer) -> list[float]:
    return [float(group["lr"]) for group in optimizer.param_groups]


def apply_lr_schedule(
    optimizer: torch.optim.Optimizer,
    base_lrs: Sequence[float],
    optimizer_step: int,
    warmup_steps: int,
    total_steps: int,
    final_ratio: float,
    decay: str,
    decay_steps: int = 0,
) -> float:
    """Linear warmup, optional stable plateau (WSD when `decay_steps > 0`), then a `linear` or `cosine` decay to `final_ratio` of the peak at `total_steps`."""
    if optimizer_step < warmup_steps:
        scale = optimizer_step / warmup_steps
    else:
        decay_start = max(warmup_steps, total_steps - decay_steps) if decay_steps > 0 else warmup_steps
        if optimizer_step <= decay_start:
            scale = 1.0
        else:
            progress = min(1.0, (optimizer_step - decay_start) / max(total_steps - decay_start, 1))
            shape = 0.5 * (1.0 - math.cos(math.pi * progress)) if decay == "cosine" else progress
            scale = 1.0 - (1.0 - final_ratio) * shape
    for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
        group["lr"] = base_lr * scale
    return scale


def validate_gradient_release_contract(args) -> None:
    # Both Molegrad and release_matrix_grads now accumulate micro-batches linearly in G.
    return


def maybe_compile_training_model(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Compile decoder layers independently while leaving their outer loop eager.

    `cce_causal_lm_loss()` bypasses the CausalLM wrapper and calls the inner
    base model directly. Keeping that base model eager makes each compiled layer
    a separate AOTAutograd region, so released matrix gradients need not wait for
    one whole-model compiled backward to return.
    """

    if not enabled:
        return model
    base = getattr(model, "model", None)
    if not isinstance(base, torch.nn.Module):
        raise RuntimeError("regional compilation requires a causal LM with a .model module")
    layers = getattr(base, "layers", None)
    if not isinstance(layers, torch.nn.ModuleList) or not layers:
        raise RuntimeError("regional compilation requires a causal LM with a nonempty .model.layers ModuleList")
    for layer in layers:
        layer.compile()
    setattr(base, "_usuitrack_compiled_layer_count", len(layers))
    return model


def run_optimizer(
    args,
    optimizer_name: str,
    model_name: str,
    train_texts: list[str],
    val_texts: list[str],
    retention_texts: list[str] | None,
    device: torch.device,
    wandb_run: Any | None = None,
) -> dict[str, float | int | str]:
    fallback_lr = args.fallback_lr
    if optimizer_name == "usuitrack":
        validate_gradient_release_contract(args)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    gc.collect()
    model, tokenizer = load_model_and_tokenizer(model_name, args.model_revision, device, args.activation_checkpointing, args.attn_implementation)
    install_packed_isolation(model, args.batching)
    adapter_named: list[tuple[str, torch.nn.Parameter]] = []
    if optimizer_name == "lora":
        adapter_named, fallback_named, param_stats = install_state_matched_lora(model, args.param_scope, args.lora_rank, args.lora_alpha)
        trainable_named = adapter_named + fallback_named
    else:
        trainable_named, param_stats = select_trainable_named_params(model, args.param_scope)
        _selected_matrix_named, fallback_named = partition_usuitrack_params(trainable_named)
    trainable = [param for _name, param in trainable_named]
    matrix_named, _trainable_fallback_named = partition_usuitrack_params(trainable_named)
    init_matrix_norm_sq = {id(param): float(param.detach().float().square().sum().item()) for _name, param in matrix_named}
    fallback_params = [param for _name, param in fallback_named]
    backward_memory_trace = BackwardMemoryTrace(device) if args.trace_backward_memory and optimizer_name == "usuitrack" else None
    if backward_memory_trace is not None:
        backward_memory_trace.install_before(matrix_named)
    if optimizer_name == "usuitrack":
        usuitrack_param_groups, policy_stats = build_usuitrack_param_groups(
            matrix_named,
            args.rank_fraction,
        )
    else:
        usuitrack_param_groups = []
        policy_stats = {"effective_rank_min": 0, "effective_rank_max": 0}
    train_batch_count = args.warmup_steps + args.max_steps
    train_batches = make_batches(tokenizer, train_texts, device, args.batch_size, args.seq_len, train_batch_count, args.batching, "synth", grad_accum_steps=args.grad_accum_steps)
    val_batches = make_batches(tokenizer, val_texts, device, args.batch_size, args.seq_len, args.val_blocks, args.batching, "synth", grad_accum_steps=args.grad_accum_steps)
    retention_batches = make_batches(tokenizer, retention_texts, device, args.batch_size, args.seq_len, args.retention_val_blocks, args.batching, "source", grad_accum_steps=args.grad_accum_steps) if retention_texts else None
    measured_train_batches = [train_batches[(args.warmup_steps + step) % len(train_batches)] for step in range(args.max_steps)]
    mean_seq_tokens = sum(batch_tokens(b) for b in measured_train_batches) / len(measured_train_batches)
    mean_sup_tokens = sum(batch_supervised_tokens(b) for b in measured_train_batches) / len(measured_train_batches)
    mean_real_tokens = sum(batch_real_tokens(b) for b in measured_train_batches) / len(measured_train_batches)
    mean_docs_per_step = sum(batch_doc_count(b) for b in measured_train_batches) / len(measured_train_batches)
    mean_fill_pct = 100.0 * mean_real_tokens / mean_seq_tokens
    print(
        f"train_batch_stats batching={args.batching} mean_seq_tokens={mean_seq_tokens:.1f} "
        f"mean_sup_tokens={mean_sup_tokens:.1f} mean_docs={mean_docs_per_step:.2f} fill_pct={mean_fill_pct:.2f}",
        flush=True,
    )

    fallback_optimizer = None
    molegrad = None
    if optimizer_name == "usuitrack":
        optimizer = UsuiTrack(
            usuitrack_param_groups,
            lr=args.usuitrack_lr,
            beta=args.beta,
            release_matrix_grads=args.release_matrix_grads,
        )
        # Accumulated every step and drained on the logging cadence, so each
        # logged point is the interval's mean rather than one sampled step.
        optimizer.diagnostics = LabDiagnostics(
            roles={param: matrix_role(name) for name, param in matrix_named},
            role_reads=tuple(args.role_reads),
            snapshot_interval=args.basis_lag_interval if args.basis_lag_diagnostic else 0,
        )
        if args.molegrad:
            molegrad = Molegrad(model, optimizer)
            # Fit, tracked and eval variants per compiled layer type exceed dynamo's default 8.
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
        if fallback_params:
            fallback_optimizer = StochasticAdamW(
                fallback_params,
                lr=fallback_lr,
                betas=(0.9, 0.99),
                eps=1e-8,
                weight_decay=0.0,
            )
        if backward_memory_trace is not None:
            backward_memory_trace.install_after(matrix_named)
        model = maybe_compile_training_model(model, args.torch_compile)
    elif optimizer_name in {"adamw", "torch_adamw"}:
        optimizer = torch.optim.AdamW(trainable, lr=args.adamw_lr, betas=(0.9, 0.95), weight_decay=0.0, fused=device.type == "cuda")
        model = maybe_compile_training_model(model, args.torch_compile)
    elif optimizer_name == "lora":
        adapter_params = [param for _name, param in adapter_named]
        optimizer = torch.optim.AdamW(
            adapter_params,
            lr=args.lora_lr,
            betas=(0.9, 0.99),
            eps=1e-8,
            weight_decay=0.0,
            fused=device.type == "cuda",
        )
        if fallback_params:
            fallback_optimizer = StochasticAdamW(
                fallback_params,
                lr=fallback_lr,
                betas=(0.9, 0.99),
                eps=1e-8,
                weight_decay=0.0,
            )
        model = maybe_compile_training_model(model, args.torch_compile)
    else:  # pragma: no cover
        raise ValueError(optimizer_name)
    base_lrs = optimizer_base_lrs(optimizer)
    fallback_base_lrs = optimizer_base_lrs(fallback_optimizer) if fallback_optimizer is not None else []

    initial_val = evaluate_loss(model, val_batches) if not args.skip_validation else float("nan")
    initial_retention_val = evaluate_loss(model, retention_batches) if retention_batches is not None and not args.skip_validation else float("nan")
    initial_weights = measure_weight_reads(matrix_named, init_matrix_norm_sq) if not args.skip_validation else {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    wandb_log(
        wandb_run,
        {
            "eval/target_loss": initial_val if not args.skip_validation else None,
            "eval/source_loss": initial_retention_val if retention_batches is not None and not args.skip_validation else None,
            **initial_weights,
        },
        step=0,
    )
    measured_steps = []
    loss_window = []
    last_diagnostics: dict[str, float] = {}
    last_eval_val = float("nan")
    last_weight_metrics: dict[str, float] = initial_weights
    last_eval_step = 0

    for step in range(args.warmup_steps):
        batch_index = step
        apply_lr_schedule(optimizer, base_lrs, step + 1, args.lr_warmup_steps, args.warmup_steps + args.max_steps, args.lr_final_ratio, args.lr_decay, args.lr_decay_steps)
        if fallback_optimizer is not None:
            apply_lr_schedule(fallback_optimizer, fallback_base_lrs, step + 1, args.lr_warmup_steps, args.warmup_steps + args.max_steps, args.lr_final_ratio, args.lr_decay, args.lr_decay_steps)
        train_step(
            model,
            optimizer,
            trainable,
            train_batches,
            batch_index,
            args.grad_accum_steps,
            False,
            fallback_optimizer,
            fallback_params,
            global_clip_params=[param for _name, param in adapter_named],
            global_clip_norm=args.lora_grad_clip_norm if optimizer_name == "lora" else None,
            molegrad=molegrad,
        )
    if optimizer_name == "lora":
        validate_lora_optimizer_state_dtype(optimizer, adapter_named[0][1].dtype)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    eval_elapsed = 0.0
    for step in range(args.max_steps):
        batch_index = args.warmup_steps + step
        global_step = step + 1
        apply_lr_schedule(optimizer, base_lrs, args.warmup_steps + global_step, args.lr_warmup_steps, args.warmup_steps + args.max_steps, args.lr_final_ratio, args.lr_decay, args.lr_decay_steps)
        if fallback_optimizer is not None:
            apply_lr_schedule(fallback_optimizer, fallback_base_lrs, args.warmup_steps + global_step, args.lr_warmup_steps, args.warmup_steps + args.max_steps, args.lr_final_ratio, args.lr_decay, args.lr_decay_steps)
        should_log_train = args.wandb_log_every > 0 and global_step % args.wandb_log_every == 0
        should_eval = args.eval_every > 0 and global_step % args.eval_every == 0
        collect_norms = should_log_train
        step_result = train_step(
            model,
            optimizer,
            trainable,
            train_batches,
            batch_index,
            args.grad_accum_steps,
            collect_norms,
            fallback_optimizer,
            fallback_params,
            global_step == args.max_steps,
            backward_memory_trace if global_step == args.max_steps else None,
            [param for _name, param in adapter_named],
            args.lora_grad_clip_norm if optimizer_name == "lora" else None,
            molegrad,
        )
        measured_steps.append(step_result)
        loss_window.append(step_result["loss"])
        train_loss = None
        if should_log_train:
            train_loss = scalar(torch.stack(loss_window).mean())
            loss_window.clear()
            train_metrics = {
                "train/loss": train_loss,
                "train/grad_norm": scalar(step_result["grad_norm"]),
                "train/grad_norm_median_tensor": scalar(step_result["grad_norm_median_tensor"]),
                "train/param_norm": scalar_or_none(step_result["param_norm"]),
                "train/lr": optimizer.param_groups[0]["lr"],
            }
            last_diagnostics = pop_optimizer_diagnostics(optimizer)
            train_metrics.update(last_diagnostics)
            wandb_log(
                wandb_run,
                train_metrics,
                step=global_step,
            )
        if should_eval and not args.skip_validation:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            eval_start = time.perf_counter()
            eval_val = evaluate_loss(model, val_batches)
            eval_retention_val = evaluate_loss(model, retention_batches) if retention_batches is not None else None
            eval_weights = measure_weight_reads(matrix_named, init_matrix_norm_sq)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            eval_elapsed += time.perf_counter() - eval_start
            last_eval_val = eval_val
            last_weight_metrics = eval_weights
            last_eval_step = global_step
            wandb_log(
                wandb_run,
                {
                    "eval/target_loss": eval_val,
                    "eval/source_loss": eval_retention_val,
                    **eval_weights,
                },
                step=global_step,
            )
        if should_log_train or should_eval:
            avg_step_seconds = (time.perf_counter() - start_time - eval_elapsed) / global_step
            console_train_loss = train_loss if train_loss is not None else scalar(step_result["loss"])
            print(
                f"step={global_step} train_loss={console_train_loss:.6f} eval_loss={last_eval_val:.6f} "
                f"avg_step_seconds={avg_step_seconds:.4f}",
                flush=True,
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    measured_elapsed = time.perf_counter() - start_time
    training_elapsed = measured_elapsed - eval_elapsed
    training_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    training_peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    memory_result = measured_steps[-1] if measured_steps else {}
    if device.type == "cuda" and memory_result:
        training_peak = max(
            training_peak,
            int(memory_result.get("_memory_prior_peak_allocated", 0)),
            *(int(value) for key, value in memory_result.items() if key.endswith("_peak_allocated")),
        )
        training_peak_reserved = max(
            training_peak_reserved,
            int(memory_result.get("_memory_prior_peak_reserved", 0)),
            *(int(value) for key, value in memory_result.items() if key.endswith("_peak_reserved")),
        )
    final_val = evaluate_loss(model, val_batches) if not args.skip_validation else float("nan")
    final_retention_val = evaluate_loss(model, retention_batches) if retention_batches is not None and not args.skip_validation else float("nan")
    final_weights = (
        last_weight_metrics
        if not args.skip_validation and last_eval_step == global_step
        else (measure_weight_reads(matrix_named, init_matrix_norm_sq) if not args.skip_validation else {})
    )
    if not args.skip_validation:
        print_final_eval_sample(model, tokenizer, val_texts, args)
        wandb_log(
            wandb_run,
            {
                "eval/target_loss": final_val,
                "eval/source_loss": final_retention_val if retention_batches is not None else None,
                **final_weights,
            },
            step=global_step,
        )
    post_eval_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    post_eval_peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    post_eval_peak = max(post_eval_peak, training_peak)
    post_eval_peak_reserved = max(post_eval_peak_reserved, training_peak_reserved)
    measured_losses = [step["loss"] for step in measured_steps]
    measured_grad_norms = [step["grad_norm"] for step in measured_steps]
    measured_param_norms = [step["param_norm"] for step in measured_steps]
    state_bytes = optimizer_state_bytes_by_category(optimizer)
    fallback_state_bytes = optimizer_state_bytes_by_category(fallback_optimizer)["total"] if fallback_optimizer is not None else state_bytes["fallback"]
    adapter_param_bytes = sum(param.numel() * param.element_size() for _name, param in adapter_named)
    adapter_optimizer_state_bytes = state_bytes["total"] if optimizer_name == "lora" else 0
    matrix_state_bytes = adapter_param_bytes + adapter_optimizer_state_bytes if optimizer_name == "lora" else state_bytes["matrix"]
    total_state_bytes = matrix_state_bytes + fallback_state_bytes if optimizer_name in {"usuitrack", "lora"} else state_bytes["total"]
    compiled_layer_count = int(getattr(getattr(model, "model", None), "_usuitrack_compiled_layer_count", 0))
    result = {
        "optimizer": optimizer_name,
        "rank": args.lora_rank if optimizer_name == "lora" else 0,
        "rank_fraction": args.rank_fraction if optimizer_name == "usuitrack" else 0.0,
        "lora_alpha": args.lora_alpha if optimizer_name == "lora" else 0,
        "lora_adapter_dtype": str(adapter_named[0][1].dtype).removeprefix("torch.") if optimizer_name == "lora" else "n/a",
        "lora_optimizer_state_dtype": str(adapter_named[0][1].dtype).removeprefix("torch.") if optimizer_name == "lora" else "n/a",
        "lora_adapter_param_bytes": adapter_param_bytes,
        "lora_optimizer_state_bytes": adapter_optimizer_state_bytes,
        "lora_lr": args.lora_lr if optimizer_name == "lora" else 0.0,
        "lora_beta1": 0.9 if optimizer_name == "lora" else 0.0,
        "lora_beta2": 0.99 if optimizer_name == "lora" else 0.0,
        "lora_grad_clip_norm": args.lora_grad_clip_norm if optimizer_name == "lora" else 0.0,
        "effective_rank_min": policy_stats["effective_rank_min"] if optimizer_name == "usuitrack" else 0,
        "effective_rank_max": policy_stats["effective_rank_max"] if optimizer_name == "usuitrack" else 0,
        "lr_warmup_steps": args.lr_warmup_steps,
        "lr_final_ratio": args.lr_final_ratio,
        "lr_decay": args.lr_decay,
        "release_matrix_grads": args.release_matrix_grads if optimizer_name == "usuitrack" else False,
        "fallback_lr": fallback_lr if optimizer_name in {"usuitrack", "lora"} and fallback_params else 0.0,
        # StochasticAdamW dispatches per parameter: bf16 parameters get bf16
        # moments accumulated in fp32 and written back stochastically, fp32
        # parameters get plain fp32 state. So this reports what the fallback set
        # actually holds rather than a single assumed dtype.
        "fallback_state_dtype": (
            "/".join(sorted({str(param.dtype).removeprefix("torch.") for param in fallback_params}))
            if optimizer_name in {"usuitrack", "lora"} and fallback_params
            else "n/a"
        ),
        "activation_checkpointing": args.activation_checkpointing,
        "torch_compile": args.torch_compile,
        "compile_scope": "decoder_layer" if args.torch_compile else "off",
        "compiled_layer_count": compiled_layer_count,
        "attn_implementation": getattr(getattr(model, "config", None), "_attn_implementation", "n/a"),
        "batching": args.batching,
        "loss_impl": "cce",
        "skip_validation": args.skip_validation,
        "actual_sequence_tokens": batch_tokens(train_batches[0]),
        "actual_supervised_tokens": mean_sup_tokens,
        "tokens_per_optimizer_step": mean_seq_tokens,
        "supervised_tokens_per_optimizer_step": mean_sup_tokens,
        "mean_docs_per_step": mean_docs_per_step,
        "fill_pct": mean_fill_pct,
        "measured_tokens_per_second": (mean_seq_tokens * args.max_steps) / training_elapsed,
        "measured_supervised_tokens_per_second": (mean_sup_tokens * args.max_steps) / training_elapsed,
        "measured_tokens_per_second_with_eval": (mean_seq_tokens * args.max_steps) / measured_elapsed,
        "matrix_state_bytes": matrix_state_bytes,
        "fallback_state_bytes": fallback_state_bytes,
        "state_bytes": total_state_bytes,
        "initial_val_loss": initial_val,
        "final_val_loss": final_val,
        "initial_retention_val_loss": initial_retention_val,
        "final_retention_val_loss": final_retention_val,
        "retention_val_loss_delta": final_retention_val - initial_retention_val,
        "final_weight_norm": final_weights.get("weights/norm", float("nan")),
        "final_weight_norm_ratio": final_weights.get("weights/norm_ratio", float("nan")),
        "final_weight_stable_rank": final_weights.get("weights/stable_rank", float("nan")),
        "final_weight_participation": final_weights.get("weights/participation", float("nan")),
        "last_measured_train_loss": scalar(measured_losses[-1]),
        "last_logged_grad_norm": last_finite_scalar(measured_grad_norms),
        "last_logged_param_norm": last_finite_scalar(measured_param_norms),
        **{f"last_logged_{key.removeprefix('opt/')}": value for key, value in last_diagnostics.items()},
        "measured_elapsed_seconds": measured_elapsed,
        "measured_train_elapsed_seconds": training_elapsed,
        "measured_eval_elapsed_seconds": eval_elapsed,
        "measured_step_seconds": training_elapsed / args.max_steps,
        "measured_step_seconds_with_eval": measured_elapsed / args.max_steps,
        "peak_cuda_bytes": training_peak,
        "peak_cuda_reserved_bytes": training_peak_reserved,
        "post_eval_peak_cuda_bytes": post_eval_peak,
        "post_eval_peak_cuda_reserved_bytes": post_eval_peak_reserved,
    }
    for phase in ("baseline", "forward", "backward", "optimizer"):
        for kind in ("current_allocated", "peak_allocated", "current_reserved", "peak_reserved"):
            result[f"memory_{phase}_{kind}"] = int(memory_result.get(f"memory_{phase}_{kind}", 0))
    if backward_memory_trace is not None:
        result.update(backward_memory_trace.summary())
        backward_memory_trace.close()
    del optimizer, fallback_optimizer, model, tokenizer, train_batches, val_batches, retention_batches
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Faithful pretrained-LLM SYNTH harness for UsuiTrack")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HF model name; default = {DEFAULT_MODEL}")
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION, help=f"hub commit to load the model and its remote code from; default pins {DEFAULT_MODEL}; pass main for another model's latest")
    parser.add_argument("--data-dir", default="/home/djg/.cache/nanochat/base_data_synth")
    parser.add_argument("--target-hf-dataset", default="", help="optional Hugging Face target dataset; first parquet shard only")
    parser.add_argument("--target-format", choices=("auto", "synth", "profile_text", "text"), default="auto", help="target dataset row formatter; profile_text masks profile+divider and trains only on text")
    parser.add_argument("--target-val-offset", type=int, default=9000, help="row offset for validation when --target-hf-dataset is used")
    parser.add_argument("--retention-data-dir", default="", help="optional SYNTH-format source/retention parquet directory")
    parser.add_argument("--retention-hf-dataset", default=DEFAULT_SOURCE_HF_DATASET, help=f"Hugging Face source/retention dataset; first parquet shard only; default = {DEFAULT_SOURCE_HF_DATASET}; pass an empty string to disable")
    parser.add_argument("--optimizers", default="usuitrack", help="comma-separated: usuitrack,lora,torch_adamw")
    parser.add_argument("--param-scope", choices=("full", "broad-no-embeddings", "matrices-no-embeddings"), default="broad-no-embeddings")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=500, help="ceiling on measured optimizer steps; default 500, a multiple of the eval cadence; clamped down with a warning if the dataset can't supply this many rows")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="split each step's --batch-size rows into this many micro-batches")
    parser.add_argument("--val-blocks", type=int, default=8, help="number of validation batches/blocks to build")
    parser.add_argument("--retention-val-blocks", type=int, default=8, help="number of source validation batches/blocks to build")
    parser.add_argument("--batching", choices=("synth_right_padded_no_mask", "eos_packed_no_mask", "synth_packed"), default="synth_right_padded_no_mask", help="batch construction policy; default is right-padded SYNTH; synth_packed uses zero-leakage online BFD packing")
    parser.add_argument("--rank-fraction", type=float, default=0.05, help="UsuiTrack rank_fraction: each matrix's rank is this times sqrt(rows * cols)")
    parser.add_argument("--usuitrack-lr", type=float, default=4e-5)
    parser.add_argument("--fallback-lr", type=float, default=DEFAULT_FALLBACK_LR, help="Non-matrix AdamW LR")
    parser.add_argument("--adamw-lr", type=float, default=2e-5)
    parser.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--lora-grad-clip-norm", type=float, default=1.0, help="global gradient clip for LoRA adapter parameters")
    parser.add_argument("--lr-warmup-steps", type=int, default=50, help="linearly ramp optimizer learning rates over this many optimizer steps; 0 disables")
    parser.add_argument("--lr-decay-steps", type=int, default=0, help="WSD decay tail length in optimizer steps; 0 decays across all post-warmup steps")
    parser.add_argument("--lr-final-ratio", type=float, default=1.0, help="after warmup (and optional WSD plateau), decay learning rates to this fraction of the peak at the last step; 1 holds them constant")
    parser.add_argument("--lr-decay", choices=("linear", "cosine"), default="cosine", help="shape of the decay from the peak to --lr-final-ratio")
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--role-reads", nargs="*", default=[], help="UsuiTrack reads to also log per role class, from lab_diagnostics.ROLE_READS")
    parser.add_argument("--seed", type=int, default=0, help="seed torch's RNG. Stochastic rounding draws from it on every bf16 parameter write, so without this a run is not reproducible; measured run-to-run spread without a seed was 3e-4 on target loss and 2e-3 on source")
    parser.add_argument("--basis-lag-diagnostic", action="store_true", help="add the lab snapshot reads: transport_lag and transport_curve, the reads that need a frame snapshot. The only reads that can show the frame has converged rather than orbiting; costs one [d,r] snapshot per sampled matrix")
    parser.add_argument("--basis-lag-interval", type=int, default=5, help="how many basis updates back the lag snapshot sits")
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True, help="model gradient checkpointing; default ON (bs16@seq1024 OOMs a 12GB card without it); --no-activation-checkpointing to disable")
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="compile each decoder layer independently with torch.compile (default on); the outer model loop and the optimizer remain eager",
    )
    parser.add_argument("--attn-implementation", default="sdpa", help="Transformers attention implementation; local default is sdpa until real flash kernels are available")
    parser.add_argument("--skip-validation", action="store_true", help="skip initial/final validation for throughput-only runs")
    parser.add_argument(
        "--release-matrix-grads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prepare each full matrix gradient in a post-accumulate backward hook and release it immediately while retaining the step's application in optimizer.step() (default on; requires no accumulation)",
    )
    parser.add_argument(
        "--molegrad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="tracked matrices never form G; each backward returns Z and the diagonal aim from X and delta instead (default on; --no-molegrad forms G). See usuitrack/molegrad.py",
    )
    parser.add_argument(
        "--trace-backward-memory",
        action="store_true",
        help="probe-only: buffer per-matrix CUDA allocator readings immediately before and after gradient preparation on the final measured backward",
    )
    parser.add_argument("--eval-every", type=int, default=100, help="periodically log target/source validation loss every N measured steps; default 100, so any run whose length is a multiple of 100 evaluates at each multiple and at its end; 0 disables")
    parser.add_argument("--no-final-sample", dest="final_sample", action="store_false", help="disable final qualitative generation from a target eval prompt")
    parser.set_defaults(final_sample=True)
    parser.add_argument("--final-sample-row", type=int, default=0, help="target eval row index used for final qualitative generation")
    parser.add_argument("--final-sample-max-seq-len", type=int, default=4096, help="maximum prompt+generated token length for final qualitative generation")
    parser.add_argument("--final-sample-temperature", type=float, default=0.6)
    parser.add_argument("--final-sample-top-k", type=int, default=20)
    parser.add_argument("--final-sample-top-p", type=float, default=0.95)
    parser.add_argument("--final-sample-repetition-penalty", type=float, default=1.1, help="mild repetition penalty for final qualitative generation; 1.0 disables")
    parser.add_argument("--allow-dirty-final-sample", action="store_true", help="allow printing target-HF samples for non-SYNTH formats; never enable for dirty/NSFW datasets")
    parser.add_argument("--wandb-run", default="", help="wandb run name; empty disables wandb")
    parser.add_argument("--wandb-entity", default="pink-marker")
    parser.add_argument("--wandb-project", default="usuitrack")
    parser.add_argument("--wandb-log-every", type=int, default=25, help="log train loss and optimizer diagnostics every N measured steps; basis_capture always measures the held frame before that step's basis movement")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    validate_gradient_release_contract(args)

    if args.warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if args.grad_accum_steps <= 0 or args.batch_size % args.grad_accum_steps:
        raise ValueError("grad_accum_steps must be positive and divide batch_size")
    if args.seq_len <= 1:
        raise ValueError("seq_len must be greater than 1")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.val_blocks <= 0:
        raise ValueError("val_blocks must be positive")
    if args.retention_val_blocks <= 0:
        raise ValueError("retention_val_blocks must be positive")
    if args.eval_every < 0:
        raise ValueError("eval_every must be non-negative")
    if args.final_sample_row < 0:
        raise ValueError("final_sample_row must be non-negative")
    if args.final_sample_max_seq_len <= 1:
        raise ValueError("final_sample_max_seq_len must be greater than 1")
    if args.final_sample_temperature <= 0:
        raise ValueError("final_sample_temperature must be positive")
    if args.final_sample_top_k <= 0:
        raise ValueError("final_sample_top_k must be positive")
    if not 0 < args.final_sample_top_p <= 1:
        raise ValueError("final_sample_top_p must be in (0, 1]")
    if args.final_sample_repetition_penalty <= 0:
        raise ValueError("final_sample_repetition_penalty must be positive")
    if args.wandb_log_every < 0:
        raise ValueError("wandb_log_every must be non-negative")
    if args.retention_data_dir and args.retention_hf_dataset:
        raise ValueError("Use either --retention-data-dir or --retention-hf-dataset, not both")
    if args.rank_fraction <= 0:
        raise ValueError("rank_fraction must be positive")
    if args.lora_rank <= 0:
        raise ValueError("lora_rank must be positive")
    if args.lora_alpha <= 0:
        raise ValueError("lora_alpha must be positive")
    if args.lora_grad_clip_norm <= 0:
        raise ValueError("lora_grad_clip_norm must be positive")
    if args.lr_warmup_steps < 0:
        raise ValueError("lr_warmup_steps must be non-negative")
    if args.lr_decay_steps < 0:
        raise ValueError("lr_decay_steps must be non-negative")
    if not 0 <= args.lr_final_ratio <= 1:
        raise ValueError("lr_final_ratio must be in [0, 1]")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model_name = args.model

    total_train_steps = args.warmup_steps + args.max_steps
    train_blocks = max(total_train_steps, 1)
    val_blocks = args.val_blocks
    target_source = args.data_dir
    if args.target_hf_dataset:
        train_limit = packed_text_limit(train_blocks, args.batch_size, args.seq_len)
        if train_limit > args.target_val_offset:
            while train_blocks > 1 and packed_text_limit(train_blocks, args.batch_size, args.seq_len) > args.target_val_offset:
                train_blocks -= 1
            train_limit = packed_text_limit(train_blocks, args.batch_size, args.seq_len)
            clamped_total_steps = train_blocks
            clamped_max_steps = max(clamped_total_steps - args.warmup_steps, 1)
            print(
                f"warning: --max-steps {args.max_steps} needs {packed_text_limit(max(total_train_steps, 1), args.batch_size, args.seq_len)} "
                f"training rows but only {args.target_val_offset} are available before --target-val-offset; "
                f"clamping to --max-steps {clamped_max_steps}",
                flush=True,
            )
            args.max_steps = clamped_max_steps
            total_train_steps = args.warmup_steps + args.max_steps
        train_texts, target_train_parquet = hf_first_parquet_texts(
            args.target_hf_dataset,
            limit=train_limit,
            dataset_format=args.target_format,
        )
        val_texts, target_val_parquet = hf_first_parquet_texts(
            args.target_hf_dataset,
            limit=packed_text_limit(val_blocks, args.batch_size, args.seq_len),
            dataset_format=args.target_format,
            offset=args.target_val_offset,
        )
        target_source = f"{args.target_hf_dataset}:{target_train_parquet}:format={args.target_format}:val_offset={args.target_val_offset}"
        if target_train_parquet != target_val_parquet:
            target_source += f":val_parquet={target_val_parquet}"
    else:
        train_texts = synth_texts(Path(args.data_dir), "train", limit=packed_text_limit(train_blocks, args.batch_size, args.seq_len))
        val_texts = synth_texts(Path(args.data_dir), "val", limit=packed_text_limit(val_blocks, args.batch_size, args.seq_len))
    retention_texts = None
    retention_source = "none"
    if args.retention_data_dir:
        retention_blocks = args.retention_val_blocks
        retention_texts = synth_texts(Path(args.retention_data_dir), "val", limit=packed_text_limit(retention_blocks, args.batch_size, args.seq_len))
        retention_source = args.retention_data_dir
    elif args.retention_hf_dataset:
        retention_blocks = args.retention_val_blocks
        retention_texts, first_parquet = hf_first_parquet_texts(args.retention_hf_dataset, limit=packed_text_limit(retention_blocks, args.batch_size, args.seq_len))
        retention_source = f"{args.retention_hf_dataset}:{first_parquet}"
    print(f"device={device}")
    print(f"model={model_name} revision={args.model_revision or 'latest'}")
    print(f"target_source={target_source}")
    print(f"retention_source={retention_source}")
    print(f"train_texts={len(train_texts)} val_texts={len(val_texts)} retention_texts={len(retention_texts) if retention_texts else 0}")
    print(
        f"seq_len={args.seq_len} batch_size={args.batch_size} grad_accum_steps={args.grad_accum_steps} "
        f"warmup_steps={args.warmup_steps} max_steps={args.max_steps} param_scope={args.param_scope} "
        f"rank_fraction={args.rank_fraction} molegrad={args.molegrad} "
        f"lora_rank={args.lora_rank} lora_alpha={args.lora_alpha} lora_lr={args.lora_lr} lora_grad_clip_norm={args.lora_grad_clip_norm} "
        f"lr_warmup_steps={args.lr_warmup_steps} lr_decay_steps={args.lr_decay_steps} lr_final_ratio={args.lr_final_ratio} lr_decay={args.lr_decay} "
        f"orthogonalization=aurora "
        f"activation_checkpointing={args.activation_checkpointing} torch_compile={'decoder_layer' if args.torch_compile else 'off'} attn_implementation={args.attn_implementation or 'default'} "
        f"batching={args.batching} loss_impl=cce release_matrix_grads={args.release_matrix_grads} trace_backward_memory={args.trace_backward_memory} "
        f"skip_validation={args.skip_validation} eval_every={args.eval_every} "
        f"final_sample={args.final_sample} final_sample_max_seq_len={args.final_sample_max_seq_len} "
        f"final_sample_temperature={args.final_sample_temperature} final_sample_top_k={args.final_sample_top_k} final_sample_top_p={args.final_sample_top_p} "
        f"final_sample_repetition_penalty={args.final_sample_repetition_penalty} "
        f"wandb_run={args.wandb_run or 'none'} wandb_entity={args.wandb_entity}"
    )

    wandb_run = None
    if args.wandb_run:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_run, config=vars(args))

    try:
        for optimizer_name in [name.strip() for name in args.optimizers.split(",") if name.strip()]:
            result = run_optimizer(args, optimizer_name, model_name, train_texts, val_texts, retention_texts, device, wandb_run=wandb_run)
            prefix = optimizer_name
            for key, value in result.items():
                if key == "optimizer":
                    continue
                if isinstance(value, float):
                    print(f"{prefix}_{key}={value:.6f}")
                else:
                    print(f"{prefix}_{key}={value}")
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
