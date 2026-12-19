"""Large mixed retrieval/arithmetic experiment with a 1000-token value vocabulary.

The experiment keeps the held retrieval chunks used by the 21opB runs:

* [0, 1] is also the addition operator and should collapse toward token 0.
* [0, 2] is also the subtraction operator and should collapse toward token 0.
* [2, 1] is also the a-b-1 operator and should collapse toward token 2.

Unlike the older scripts, value tokens are exactly 0..999 and every control
token is placed above that range.  The default fixed training corpus contains
135k retrieval rows and 270k arithmetic rows.  It is trained with one process
per GPU via DistributedDataParallel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler


HELD_CHUNKS = ((0, 1), (0, 2), (2, 1))
OP_NAMES = ("add", "sub", "sub1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--retrieval-rows", type=int, default=135_000)
    parser.add_argument("--arithmetic-rows", type=int, default=270_000)
    parser.add_argument("--value-vocab-size", type=int, default=1000)
    parser.add_argument("--min-retrieval-len", type=int, default=3)
    parser.add_argument("--max-retrieval-len", type=int, default=6)
    parser.add_argument("--qgen-per-length", type=int, default=500)
    parser.add_argument("--held-per-stratum", type=int, default=256)
    parser.add_argument("--arithmetic-held-pairs", type=int, default=50_000)
    parser.add_argument("--arithmetic-eval-pairs", type=int, default=4096)
    parser.add_argument("--arithmetic-train-eval-pairs", type=int, default=4096)
    parser.add_argument("--per-gpu-batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-updates", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--memory-loss-weight", type=float, default=0.1)
    parser.add_argument("--target-loss-weight", type=float, default=2.0)
    parser.add_argument("--answer-loss-weight", type=float, default=10.0)
    parser.add_argument("--operand-loss-weight", type=float, default=0.1)
    parser.add_argument("--arithmetic-result-loss-weight", type=float, default=10.0)
    parser.add_argument("--learn-threshold", type=float, default=0.95)
    parser.add_argument("--qgen-threshold", type=float, default=0.95)
    parser.add_argument("--collapse-threshold", type=float, default=0.60)
    parser.add_argument("--stable-evals", type=int, default=20)
    parser.add_argument("--early-stop-on-stable", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite-validation-cache", action="store_true")
    args = parser.parse_args()

    if args.value_vocab_size < 16:
        parser.error("--value-vocab-size must be at least 16")
    if args.arithmetic_rows <= args.retrieval_rows:
        parser.error("--arithmetic-rows must be greater than --retrieval-rows")
    if args.arithmetic_rows % len(OP_NAMES) != 0:
        parser.error("--arithmetic-rows must be divisible by 3")
    if not 3 <= args.min_retrieval_len <= args.max_retrieval_len:
        parser.error("retrieval lengths must satisfy 3 <= min <= max")
    if args.d_model % args.n_heads != 0:
        parser.error("--d-model must be divisible by --n-heads")
    if (args.d_model // args.n_heads) % 2:
        parser.error("attention head dimension must be even for RoPE")
    if args.epochs <= 0 or args.per_gpu_batch_size <= 0:
        parser.error("epochs and batch size must be positive")
    if args.eval_every <= 0 or args.checkpoint_every <= 0:
        parser.error("evaluation and checkpoint intervals must be positive")
    if args.stable_evals <= 0:
        parser.error("--stable-evals must be positive")
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error(f"--resume-from does not exist: {args.resume_from}")
    return args


class TokenLayout:
    def __init__(self, n_values: int):
        self.n_values = n_values
        self.query = n_values
        self.sep = n_values + 1
        self.bos = n_values + 2
        self.eos = n_values + 3
        self.pad = n_values + 4
        self.vocab_size = n_values + 5

    def as_dict(self) -> dict[str, object]:
        return {
            "value_tokens": [0, self.n_values - 1],
            "addition_operator": [0, 1],
            "subtraction_operator": [0, 2],
            "sub1_operator": [2, 1],
            "query": self.query,
            "sep": self.sep,
            "bos": self.bos,
            "eos": self.eos,
            "pad": self.pad,
            "vocab_size": self.vocab_size,
        }


class RoPE(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_length = x.shape[-2]
        positions = torch.arange(
            sequence_length, device=x.device, dtype=self.inv_freq.dtype
        )
        frequencies = torch.outer(positions, self.inv_freq)
        cosine = frequencies.cos().to(x.dtype)[None, None, :, :]
        sine = frequencies.sin().to(x.dtype)[None, None, :, :]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        ).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.projection = nn.Linear(d_model, d_model, bias=False)
        self.rope = RoPE(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, d_model = x.shape
        qkv = self.qkv(x).reshape(
            batch_size, sequence_length, 3, self.n_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        q = self.rope(q.transpose(1, 2))
        k = self.rope(k.transpose(1, 2))
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).reshape(
            batch_size, sequence_length, d_model
        )
        return self.projection(attended)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads)
        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Model(nn.Module):
    def __init__(
        self, vocab_size: int, d_model: int, n_heads: int, n_layers: int
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads) for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(token_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.final_norm(hidden))


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_torch_save(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def split_evenly(total: int, keys: list[tuple[int, int]]) -> dict[tuple[int, int], int]:
    quotient, remainder = divmod(total, len(keys))
    return {
        key: quotient + int(index < remainder) for index, key in enumerate(keys)
    }


def problem_signature(memory: list[int], target_index: int) -> tuple[int, ...]:
    return (*memory, int(target_index))


def has_held_chunk(memory: list[int]) -> bool:
    return any(pair in HELD_CHUNKS for pair in zip(memory, memory[1:]))


def sample_valid_retrieval(
    rng: np.random.RandomState,
    n_values: int,
    memory_length: int,
    target_index: int,
) -> tuple[list[int], int]:
    while True:
        memory = rng.choice(n_values, size=memory_length, replace=False).tolist()
        if has_held_chunk(memory):
            continue
        target, answer = memory[target_index], memory[target_index - 1]
        if (target, answer) in HELD_CHUNKS:
            continue
        return memory, answer


def pad_sequence(sequence: list[int], maximum_length: int, pad: int) -> list[int]:
    if len(sequence) > maximum_length:
        raise ValueError("sequence exceeds configured maximum length")
    return sequence + [pad] * (maximum_length - len(sequence))


def retrieval_sequence(
    memory: list[int],
    target_index: int,
    answer: int,
    layout: TokenLayout,
    maximum_length: int,
) -> tuple[list[int], int]:
    sequence = [
        layout.bos,
        *memory,
        layout.sep,
        layout.query,
        memory[target_index],
        answer,
        layout.eos,
    ]
    target_position = len(memory) + 3
    return pad_sequence(sequence, maximum_length, layout.pad), target_position


def all_retrieval_strata(args: argparse.Namespace) -> list[tuple[int, int]]:
    return [
        (memory_length, target_index)
        for memory_length in range(
            args.min_retrieval_len, args.max_retrieval_len + 1
        )
        for target_index in range(1, memory_length)
    ]


def generate_qgen_test(
    args: argparse.Namespace, layout: TokenLayout, maximum_length: int
) -> dict[str, object]:
    rng = np.random.RandomState(args.seed + 3001)
    sequences: list[list[int]] = []
    answers: list[int] = []
    memory_lengths: list[int] = []
    target_positions: list[int] = []
    target_indices: list[int] = []
    signatures: set[tuple[int, ...]] = set()
    stratum_counts: dict[str, int] = {}

    for memory_length in range(
        args.min_retrieval_len, args.max_retrieval_len + 1
    ):
        indices = [(memory_length, i) for i in range(1, memory_length)]
        counts = split_evenly(args.qgen_per_length, indices)
        for _, target_index in indices:
            accepted = 0
            while accepted < counts[(memory_length, target_index)]:
                memory, answer = sample_valid_retrieval(
                    rng, layout.n_values, memory_length, target_index
                )
                signature = problem_signature(memory, target_index)
                if signature in signatures:
                    continue
                sequence, position = retrieval_sequence(
                    memory, target_index, answer, layout, maximum_length
                )
                signatures.add(signature)
                sequences.append(sequence)
                answers.append(answer)
                memory_lengths.append(memory_length)
                target_positions.append(position)
                target_indices.append(target_index)
                accepted += 1
            stratum_counts[f"len{memory_length}_target{target_index}"] = accepted

    return {
        "sequences": torch.tensor(sequences, dtype=torch.long),
        "answers": torch.tensor(answers, dtype=torch.long),
        "memory_lengths": torch.tensor(memory_lengths, dtype=torch.long),
        "target_positions": torch.tensor(target_positions, dtype=torch.long),
        "target_indices": torch.tensor(target_indices, dtype=torch.long),
        "signatures": signatures,
        "stratum_counts": stratum_counts,
    }


def generate_held_test(
    args: argparse.Namespace, layout: TokenLayout, maximum_length: int
) -> dict[str, object]:
    rng = np.random.RandomState(args.seed + 3002)
    sequences: list[list[int]] = []
    answers: list[int] = []
    first_tokens: list[int] = []
    pair_ids: list[int] = []
    memory_lengths: list[int] = []
    target_positions: list[int] = []
    target_indices: list[int] = []
    signatures: set[tuple[int, ...]] = set()
    stratum_counts: dict[str, int] = {}

    for pair_id, (first, second) in enumerate(HELD_CHUNKS):
        candidates = [
            value
            for value in range(layout.n_values)
            if value not in {first, second}
            and (second, value) not in HELD_CHUNKS
        ]
        if args.held_per_stratum > len(candidates):
            raise ValueError(
                "--held-per-stratum exceeds available unique X tokens"
            )
        for memory_length in range(
            args.min_retrieval_len, args.max_retrieval_len + 1
        ):
            for target_index in range(2, memory_length):
                triple_start = target_index - 2
                x_values = rng.choice(
                    candidates, size=args.held_per_stratum, replace=False
                ).tolist()
                accepted = 0
                for x_value in x_values:
                    while True:
                        pool = [
                            value
                            for value in range(layout.n_values)
                            if value not in {first, second, x_value}
                        ]
                        distractors = rng.choice(
                            pool, size=memory_length - 3, replace=False
                        ).tolist()
                        memory: list[int | None] = [None] * memory_length
                        memory[triple_start : triple_start + 3] = [
                            first,
                            second,
                            x_value,
                        ]
                        iterator = iter(distractors)
                        completed = [
                            next(iterator) if value is None else value
                            for value in memory
                        ]
                        held_positions = [
                            index
                            for index, pair in enumerate(
                                zip(completed, completed[1:])
                            )
                            if pair in HELD_CHUNKS
                        ]
                        if held_positions == [triple_start]:
                            break
                    signature = problem_signature(completed, target_index)
                    if signature in signatures:
                        continue
                    sequence, position = retrieval_sequence(
                        completed,
                        target_index,
                        second,
                        layout,
                        maximum_length,
                    )
                    signatures.add(signature)
                    sequences.append(sequence)
                    answers.append(second)
                    first_tokens.append(first)
                    pair_ids.append(pair_id)
                    memory_lengths.append(memory_length)
                    target_positions.append(position)
                    target_indices.append(target_index)
                    accepted += 1
                stratum_counts[
                    f"q{first}{second}_len{memory_length}_target{target_index}"
                ] = accepted

    return {
        "sequences": torch.tensor(sequences, dtype=torch.long),
        "answers": torch.tensor(answers, dtype=torch.long),
        "first_tokens": torch.tensor(first_tokens, dtype=torch.long),
        "pair_ids": torch.tensor(pair_ids, dtype=torch.long),
        "memory_lengths": torch.tensor(memory_lengths, dtype=torch.long),
        "target_positions": torch.tensor(target_positions, dtype=torch.long),
        "target_indices": torch.tensor(target_indices, dtype=torch.long),
        "signatures": signatures,
        "stratum_counts": stratum_counts,
    }


def generate_retrieval_training(
    args: argparse.Namespace,
    layout: TokenLayout,
    maximum_length: int,
    excluded_signatures: set[tuple[int, ...]],
) -> tuple[torch.Tensor, set[tuple[int, ...]], dict[str, int]]:
    rng = np.random.RandomState(args.seed)
    strata = all_retrieval_strata(args)
    requested = split_evenly(args.retrieval_rows, strata)
    sequences: list[list[int]] = []
    signatures: set[tuple[int, ...]] = set()
    counts: dict[str, int] = {}

    for memory_length, target_index in strata:
        accepted = 0
        while accepted < requested[(memory_length, target_index)]:
            memory, answer = sample_valid_retrieval(
                rng, layout.n_values, memory_length, target_index
            )
            signature = problem_signature(memory, target_index)
            if signature in signatures or signature in excluded_signatures:
                continue
            sequence, _ = retrieval_sequence(
                memory, target_index, answer, layout, maximum_length
            )
            signatures.add(signature)
            sequences.append(sequence)
            accepted += 1
        counts[f"len{memory_length}_target{target_index}"] = accepted
    rows = torch.tensor(sequences, dtype=torch.long)
    return rows, signatures, counts


def operation_result(
    operation_id: int, left: np.ndarray, right: np.ndarray, modulus: int
) -> np.ndarray:
    if operation_id == 0:
        return (left + right) % modulus
    if operation_id == 1:
        return (left - right) % modulus
    if operation_id == 2:
        return (left - right - 1) % modulus
    raise ValueError(f"unknown operation id {operation_id}")


def arithmetic_rows_from_pairs(
    pair_indices: np.ndarray,
    operation_id: int,
    layout: TokenLayout,
    maximum_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    left = pair_indices // layout.n_values
    right = pair_indices % layout.n_values
    result = operation_result(operation_id, left, right, layout.n_values)
    first, second = HELD_CHUNKS[operation_id]
    rows = np.full(
        (len(pair_indices), maximum_length), layout.pad, dtype=np.int64
    )
    rows[:, 0] = layout.bos
    rows[:, 1] = left
    rows[:, 2] = first
    rows[:, 3] = second
    rows[:, 4] = right
    rows[:, 5] = result
    rows[:, 6] = layout.eos
    return (
        torch.from_numpy(rows),
        torch.full((len(rows),), operation_id, dtype=torch.long),
        torch.from_numpy(result.astype(np.int64)),
    )


def generate_arithmetic_data(
    args: argparse.Namespace, layout: TokenLayout, maximum_length: int
) -> dict[str, object]:
    total_pairs = layout.n_values * layout.n_values
    rows_per_operation = args.arithmetic_rows // len(OP_NAMES)
    if args.arithmetic_held_pairs + rows_per_operation > total_pairs:
        raise ValueError(
            "arithmetic held pairs plus per-operation training pairs exceed "
            "the number of unique operand pairs"
        )
    if args.arithmetic_eval_pairs > args.arithmetic_held_pairs:
        raise ValueError("arithmetic eval pairs exceed held arithmetic pairs")
    if args.arithmetic_train_eval_pairs > rows_per_operation:
        raise ValueError("train arithmetic eval pairs exceed training pairs")

    split_rng = np.random.RandomState(args.seed + 7001)
    held_pairs = split_rng.choice(
        total_pairs, size=args.arithmetic_held_pairs, replace=False
    )
    held_mask = np.zeros(total_pairs, dtype=bool)
    held_mask[held_pairs] = True
    train_pool = np.flatnonzero(~held_mask)

    training_rows: list[torch.Tensor] = []
    training_types: list[torch.Tensor] = []
    train_eval_rows: list[torch.Tensor] = []
    train_eval_operation_ids: list[torch.Tensor] = []
    train_eval_answers: list[torch.Tensor] = []
    held_eval_rows: list[torch.Tensor] = []
    held_eval_operation_ids: list[torch.Tensor] = []
    held_eval_answers: list[torch.Tensor] = []
    train_pair_hashes: dict[str, str] = {}
    coverage: dict[str, dict[str, int]] = {}

    held_eval_pairs = np.sort(held_pairs)[: args.arithmetic_eval_pairs]
    for operation_id, operation_name in enumerate(OP_NAMES):
        rng = np.random.RandomState(args.seed + 7100 + operation_id)
        selected = rng.choice(train_pool, size=rows_per_operation, replace=False)
        rows, operation_ids, answers = arithmetic_rows_from_pairs(
            selected, operation_id, layout, maximum_length
        )
        training_rows.append(rows)
        training_types.append(torch.ones(len(rows), dtype=torch.long))
        train_eval_rows.append(rows[: args.arithmetic_train_eval_pairs].clone())
        train_eval_operation_ids.append(
            operation_ids[: args.arithmetic_train_eval_pairs].clone()
        )
        train_eval_answers.append(
            answers[: args.arithmetic_train_eval_pairs].clone()
        )

        eval_rows, eval_ids, eval_answers = arithmetic_rows_from_pairs(
            held_eval_pairs, operation_id, layout, maximum_length
        )
        held_eval_rows.append(eval_rows)
        held_eval_operation_ids.append(eval_ids)
        held_eval_answers.append(eval_answers)
        train_pair_hashes[operation_name] = hashlib.sha256(
            np.sort(selected).tobytes()
        ).hexdigest()
        left = selected // layout.n_values
        right = selected % layout.n_values
        results = operation_result(operation_id, left, right, layout.n_values)
        coverage[operation_name] = {
            "unique_left_tokens": int(len(np.unique(left))),
            "unique_right_tokens": int(len(np.unique(right))),
            "unique_result_tokens": int(len(np.unique(results))),
        }
        if min(coverage[operation_name].values()) != layout.n_values:
            raise AssertionError(
                f"arithmetic token coverage incomplete for {operation_name}"
            )

    rows = torch.cat(training_rows)
    types = torch.cat(training_types)
    if len(set(map(tuple, rows.tolist()))) != len(rows):
        raise AssertionError("arithmetic serialized rows are not unique")
    return {
        "rows": rows,
        "types": types,
        "train_eval_rows": torch.cat(train_eval_rows),
        "train_eval_operation_ids": torch.cat(train_eval_operation_ids),
        "train_eval_answers": torch.cat(train_eval_answers),
        "held_eval_rows": torch.cat(held_eval_rows),
        "held_eval_operation_ids": torch.cat(held_eval_operation_ids),
        "held_eval_answers": torch.cat(held_eval_answers),
        "held_pair_hash": hashlib.sha256(np.sort(held_pairs).tobytes()).hexdigest(),
        "train_pair_hashes": train_pair_hashes,
        "coverage": coverage,
        "rows_per_operation": rows_per_operation,
    }


def build_data_bundle(args: argparse.Namespace, layout: TokenLayout) -> tuple[dict, dict, dict]:
    started = time.time()
    maximum_length = args.max_retrieval_len + 6
    qgen = generate_qgen_test(args, layout, maximum_length)
    held = generate_held_test(args, layout, maximum_length)
    if not qgen["signatures"].isdisjoint(held["signatures"]):
        raise AssertionError("qgen and held retrieval tests overlap")
    excluded = qgen["signatures"] | held["signatures"]
    retrieval_rows, retrieval_signatures, retrieval_counts = (
        generate_retrieval_training(
            args, layout, maximum_length, excluded
        )
    )
    if not retrieval_signatures.isdisjoint(excluded):
        raise AssertionError("retrieval training/test overlap")
    if len(set(map(tuple, retrieval_rows.tolist()))) != len(retrieval_rows):
        raise AssertionError("retrieval training rows are not unique")

    arithmetic = generate_arithmetic_data(args, layout, maximum_length)
    retrieval_types = torch.zeros(len(retrieval_rows), dtype=torch.long)
    train_rows = torch.cat([retrieval_rows, arithmetic["rows"]])
    train_types = torch.cat([retrieval_types, arithmetic["types"]])
    shuffle_rng = np.random.RandomState(args.seed + 9001)
    order = torch.from_numpy(shuffle_rng.permutation(len(train_rows)))
    train_rows = train_rows[order]
    train_types = train_types[order]

    data_hash = hashlib.sha256(train_rows.numpy().tobytes()).hexdigest()
    bundle = {
        "train_rows": train_rows,
        "train_types": train_types,
        "qgen_sequences": qgen["sequences"],
        "qgen_answers": qgen["answers"],
        "qgen_memory_lengths": qgen["memory_lengths"],
        "qgen_target_positions": qgen["target_positions"],
        "qgen_target_indices": qgen["target_indices"],
        "held_sequences": held["sequences"],
        "held_answers": held["answers"],
        "held_first_tokens": held["first_tokens"],
        "held_pair_ids": held["pair_ids"],
        "held_memory_lengths": held["memory_lengths"],
        "held_target_positions": held["target_positions"],
        "held_target_indices": held["target_indices"],
        "arith_train_eval_rows": arithmetic["train_eval_rows"],
        "arith_train_eval_operation_ids": arithmetic[
            "train_eval_operation_ids"
        ],
        "arith_train_eval_answers": arithmetic["train_eval_answers"],
        "arith_held_eval_rows": arithmetic["held_eval_rows"],
        "arith_held_eval_operation_ids": arithmetic[
            "held_eval_operation_ids"
        ],
        "arith_held_eval_answers": arithmetic["held_eval_answers"],
    }
    training_manifest = {
        "total_rows": len(train_rows),
        "retrieval_rows": len(retrieval_rows),
        "arithmetic_rows": len(arithmetic["rows"]),
        "arithmetic_to_retrieval_ratio": len(arithmetic["rows"])
        / len(retrieval_rows),
        "retrieval_unique_rows": len(set(map(tuple, retrieval_rows.tolist()))),
        "retrieval_unique_problem_signatures": len(retrieval_signatures),
        "retrieval_test_overlap": len(retrieval_signatures & excluded),
        "retrieval_stratum_counts": retrieval_counts,
        "arithmetic_rows_per_operation": arithmetic["rows_per_operation"],
        "arithmetic_all_rows_unique": True,
        "arithmetic_held_pairs": args.arithmetic_held_pairs,
        "arithmetic_held_pair_hash": arithmetic["held_pair_hash"],
        "arithmetic_train_pair_hashes": arithmetic["train_pair_hashes"],
        "arithmetic_token_coverage": arithmetic["coverage"],
        "serialized_mixed_rows_sha256": data_hash,
        "generated_seconds": time.time() - started,
    }
    test_manifest = {
        "qgen_rows": len(qgen["sequences"]),
        "held_retrieval_rows": len(held["sequences"]),
        "qgen_unique_signatures": len(qgen["signatures"]),
        "held_unique_signatures": len(held["signatures"]),
        "qgen_held_overlap": len(qgen["signatures"] & held["signatures"]),
        "train_test_overlap": len(retrieval_signatures & excluded),
        "qgen_stratum_counts": qgen["stratum_counts"],
        "held_stratum_counts": held["stratum_counts"],
        "arithmetic_train_eval_rows": len(arithmetic["train_eval_rows"]),
        "arithmetic_held_eval_rows": len(arithmetic["held_eval_rows"]),
    }
    return bundle, training_manifest, test_manifest


def distributed_context() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP training requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return rank, world_size, local_rank, distributed


def barrier(distributed: bool) -> None:
    if distributed:
        dist.barrier()


def prepare_bundle(
    args: argparse.Namespace,
    layout: TokenLayout,
    rank: int,
    distributed: bool,
) -> dict:
    args.run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.run_dir / "data_bundle.pt"
    manifest_path = args.run_dir / "training_data_manifest.json"
    should_generate = not cache_path.exists() or args.overwrite_validation_cache
    if rank == 0 and should_generate:
        bundle, training_manifest, test_manifest = build_data_bundle(args, layout)
        atomic_torch_save(cache_path, bundle)
        atomic_json(manifest_path, training_manifest)
        atomic_json(args.run_dir / "test_data_manifest.json", test_manifest)
        print(
            "DATA_OK "
            f"total={training_manifest['total_rows']} "
            f"retrieval={training_manifest['retrieval_rows']} "
            f"arithmetic={training_manifest['arithmetic_rows']} "
            f"ratio={training_manifest['arithmetic_to_retrieval_ratio']:.2f} "
            f"retrieval_test_overlap=0 "
            f"generated_in={training_manifest['generated_seconds']:.1f}s",
            flush=True,
        )
    barrier(distributed)
    try:
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(cache_path, map_location="cpu")


def loss_weights(
    sequences: torch.Tensor,
    row_types: torch.Tensor,
    layout: TokenLayout,
    args: argparse.Namespace,
) -> torch.Tensor:
    targets = sequences[:, 1:]
    weights = torch.zeros_like(targets, dtype=torch.float32)
    valid = targets != layout.pad
    retrieval_mask = row_types == 0
    arithmetic_mask = ~retrieval_mask

    if retrieval_mask.any():
        retrieval_rows = sequences[retrieval_mask]
        retrieval_targets = targets[retrieval_mask]
        positions = torch.arange(
            retrieval_targets.shape[1], device=sequences.device
        )[None, :]
        sep_positions = (
            (retrieval_rows == layout.sep).to(torch.int64).argmax(dim=1)[:, None]
        )
        retrieval_weights = torch.zeros_like(
            retrieval_targets, dtype=torch.float32
        )
        retrieval_weights[positions < sep_positions - 1] = (
            args.memory_loss_weight
        )
        retrieval_weights[positions == sep_positions - 1] = 1.0
        retrieval_weights[positions == sep_positions] = 1.0
        retrieval_weights[positions == sep_positions + 1] = (
            args.target_loss_weight
        )
        retrieval_weights[positions == sep_positions + 2] = (
            args.answer_loss_weight
        )
        retrieval_weights[positions == sep_positions + 3] = 1.0
        retrieval_weights[retrieval_targets == layout.pad] = 0.0
        weights[retrieval_mask] = retrieval_weights

    if arithmetic_mask.any():
        arithmetic_weights = torch.zeros_like(
            targets[arithmetic_mask], dtype=torch.float32
        )
        arithmetic_weights[:, 0] = args.operand_loss_weight
        arithmetic_weights[:, 1] = 1.0
        arithmetic_weights[:, 2] = 1.0
        arithmetic_weights[:, 3] = args.operand_loss_weight
        arithmetic_weights[:, 4] = args.arithmetic_result_loss_weight
        arithmetic_weights[:, 5] = 1.0
        weights[arithmetic_mask] = arithmetic_weights

    if not torch.equal(weights > 0, valid):
        raise AssertionError("loss-role weights do not cover exactly valid labels")
    return weights


def mixed_loss(
    logits: torch.Tensor,
    sequences: torch.Tensor,
    row_types: torch.Tensor,
    layout: TokenLayout,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    targets = sequences[:, 1:].clone()
    targets[targets == layout.pad] = -100
    token_loss = F.cross_entropy(
        logits.reshape(-1, layout.vocab_size),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(targets)
    weights = loss_weights(sequences, row_types, layout, args)
    optimized = (token_loss * weights).sum() / weights.sum()
    uniform = token_loss[targets != -100].mean()
    return optimized, uniform


def read_probabilities(
    model: nn.Module,
    device: torch.device,
    sequences: torch.Tensor,
    positions: torch.Tensor,
    batch_size: int,
    use_bf16: bool,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size].to(
            device, non_blocking=True
        )
        batch_positions = positions[start : start + batch_size].to(
            device, non_blocking=True
        )
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            logits = model(batch)
            row_ids = torch.arange(len(batch), device=device)
            probabilities = torch.softmax(
                logits[row_ids, batch_positions].float(), dim=-1
            )
        outputs.append(probabilities.cpu())
    return torch.cat(outputs)


def evaluate_retrieval(
    model: nn.Module,
    device: torch.device,
    bundle: dict,
    args: argparse.Namespace,
    use_bf16: bool,
) -> dict[str, float]:
    qgen_probabilities = read_probabilities(
        model,
        device,
        bundle["qgen_sequences"],
        bundle["qgen_target_positions"],
        args.eval_batch_size,
        use_bf16,
    )
    qgen_predictions = qgen_probabilities.argmax(dim=-1)
    qgen_answers = bundle["qgen_answers"]
    output: dict[str, float] = {
        "qgen_acc": float((qgen_predictions == qgen_answers).float().mean())
    }
    for memory_length in range(
        args.min_retrieval_len, args.max_retrieval_len + 1
    ):
        mask = bundle["qgen_memory_lengths"] == memory_length
        output[f"qgen_len{memory_length}_acc"] = float(
            (qgen_predictions[mask] == qgen_answers[mask]).float().mean()
        )

    held_probabilities = read_probabilities(
        model,
        device,
        bundle["held_sequences"],
        bundle["held_target_positions"],
        args.eval_batch_size,
        use_bf16,
    )
    held_predictions = held_probabilities.argmax(dim=-1)
    for pair_id, (first, second) in enumerate(HELD_CHUNKS):
        mask = bundle["held_pair_ids"] == pair_id
        predictions = held_predictions[mask]
        accuracy = float((predictions == second).float().mean())
        first_rate = float((predictions == first).float().mean())
        output[f"q{first}{second}_acc"] = accuracy
        output[f"q{first}{second}_first"] = first_rate
        output[f"q{first}{second}_other"] = max(
            0.0, 1.0 - accuracy - first_rate
        )
    return output


def evaluate_arithmetic_split(
    model: nn.Module,
    device: torch.device,
    rows: torch.Tensor,
    operation_ids: torch.Tensor,
    answers: torch.Tensor,
    args: argparse.Namespace,
    use_bf16: bool,
) -> dict[str, float]:
    positions = torch.full((len(rows),), 4, dtype=torch.long)
    probabilities = read_probabilities(
        model,
        device,
        rows,
        positions,
        args.eval_batch_size,
        use_bf16,
    )
    predictions = probabilities.argmax(dim=-1)
    output: dict[str, float] = {}
    for operation_id, operation_name in enumerate(OP_NAMES):
        mask = operation_ids == operation_id
        output[operation_name] = float(
            (predictions[mask] == answers[mask]).float().mean()
        )
    return output


def learning_rate_factor(
    update: int, warmup_updates: int, total_updates: int, min_ratio: float
) -> float:
    if warmup_updates > 0 and update < warmup_updates:
        return max(1e-3, (update + 1) / warmup_updates)
    progress = (update - warmup_updates) / max(
        1, total_updates - warmup_updates
    )
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    updates: int,
    record: dict,
) -> None:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "optimizer_updates": updates,
        "metrics": record,
    }
    atomic_torch_save(path, state)


def main() -> None:
    args = parse_args()
    layout = TokenLayout(args.value_vocab_size)
    rank, world_size, local_rank, distributed = distributed_context()
    is_primary = rank == 0
    try:
        if args.validate_only and distributed:
            raise ValueError("run --validate-only without torchrun")
        bundle = prepare_bundle(args, layout, rank, distributed)
        if args.validate_only:
            if is_primary:
                print("VALIDATION_OK", flush=True)
            return

        if not torch.cuda.is_available():
            raise RuntimeError("formal mixed training requires CUDA")
        device = torch.device("cuda", local_rank)
        use_bf16 = not args.no_bf16 and torch.cuda.is_bf16_supported()
        torch.set_float32_matmul_precision("high")
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        model = Model(
            layout.vocab_size,
            args.d_model,
            args.n_heads,
            args.n_layers,
        ).to(device)
        if distributed:
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
                static_graph=True,
            )
        core = model.module if distributed else model

        dataset = TensorDataset(bundle["train_rows"], bundle["train_types"])
        sampler = (
            DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
                drop_last=False,
            )
            if distributed
            else None
        )
        generator = torch.Generator().manual_seed(args.seed)
        loader_options: dict[str, object] = {
            "dataset": dataset,
            "batch_size": args.per_gpu_batch_size,
            "shuffle": sampler is None,
            "sampler": sampler,
            "num_workers": args.num_workers,
            "pin_memory": True,
            "persistent_workers": args.num_workers > 0,
            "generator": generator,
        }
        if args.num_workers > 0:
            loader_options["prefetch_factor"] = 2
        loader = DataLoader(**loader_options)
        steps_per_epoch = len(loader)
        total_updates = steps_per_epoch * args.epochs
        global_batch_size = args.per_gpu_batch_size * world_size

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda update: learning_rate_factor(
                update,
                args.warmup_updates,
                total_updates,
                args.min_lr_ratio,
            ),
        )

        start_epoch = 0
        updates = 0
        if args.resume_from is not None:
            try:
                resume_state = torch.load(
                    args.resume_from, map_location=device, weights_only=False
                )
            except TypeError:
                resume_state = torch.load(args.resume_from, map_location=device)
            core.load_state_dict(resume_state["model"])
            optimizer.load_state_dict(resume_state["optimizer"])
            scheduler.load_state_dict(resume_state["scheduler"])
            start_epoch = int(resume_state["epoch"]) + 1
            updates = int(resume_state["optimizer_updates"])
            expected_updates = start_epoch * steps_per_epoch
            if updates != expected_updates:
                raise ValueError(
                    "resume checkpoint update count does not match the current "
                    f"training layout: {updates} != {expected_updates}"
                )
            if start_epoch >= args.epochs:
                raise ValueError(
                    "resume checkpoint is already at or beyond the requested "
                    f"epoch count: start={start_epoch}, epochs={args.epochs}"
                )
        barrier(distributed)

        if is_primary:
            checkpoints = args.run_dir / "checkpoints"
            checkpoints.mkdir(parents=True, exist_ok=True)
            config = {
                "task": "mixed_variable_retrieval_modular_arithmetic_1000_tokens",
                "seed": args.seed,
                "token_layout": layout.as_dict(),
                "held_retrieval_chunks": [list(pair) for pair in HELD_CHUNKS],
                "retrieval_rows": args.retrieval_rows,
                "arithmetic_rows": args.arithmetic_rows,
                "arithmetic_to_retrieval_ratio": args.arithmetic_rows
                / args.retrieval_rows,
                "arithmetic_operations": {
                    "01": "(a+b) mod value_vocab_size",
                    "02": "(a-b) mod value_vocab_size",
                    "21": "(a-b-1) mod value_vocab_size",
                },
                "epochs": args.epochs,
                "world_size": world_size,
                "per_gpu_batch_size": args.per_gpu_batch_size,
                "global_batch_size": global_batch_size,
                "steps_per_epoch": steps_per_epoch,
                "total_optimizer_updates": total_updates,
                "resume_from": (
                    str(args.resume_from) if args.resume_from is not None else None
                ),
                "start_epoch": start_epoch,
                "learning_rate": args.learning_rate,
                "min_lr_ratio": args.min_lr_ratio,
                "warmup_updates": args.warmup_updates,
                "weight_decay": args.weight_decay,
                "loss_weights": {
                    "retrieval_memory": args.memory_loss_weight,
                    "retrieval_target": args.target_loss_weight,
                    "retrieval_answer": args.answer_loss_weight,
                    "arithmetic_operand": args.operand_loss_weight,
                    "arithmetic_result": args.arithmetic_result_loss_weight,
                },
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_layers": args.n_layers,
                "parameter_count": sum(p.numel() for p in core.parameters()),
                "precision": "bf16" if use_bf16 else "fp32",
                "distributed_backend": "nccl" if distributed else "none",
                "evaluation": {
                    "eval_every_epochs": args.eval_every,
                    "learn_threshold": args.learn_threshold,
                    "qgen_threshold": args.qgen_threshold,
                    "correct_direction_collapse_threshold": args.collapse_threshold,
                    "stable_consecutive_evaluations": args.stable_evals,
                    "early_stop_on_stable": args.early_stop_on_stable,
                },
            }
            atomic_json(args.run_dir / "config.json", config)
            print(
                f"TRAIN_DESIGN epochs={args.epochs} world={world_size} "
                f"per_gpu_batch={args.per_gpu_batch_size} "
                f"global_batch={global_batch_size} "
                f"steps_per_epoch={steps_per_epoch} "
                f"total_updates={total_updates} bf16={use_bf16}",
                flush=True,
            )
            print(
                f"MODEL {args.n_layers}L{args.n_heads}H d{args.d_model} "
                f"vocab={layout.vocab_size} "
                f"parameters={config['parameter_count']} GPUs={world_size}",
                flush=True,
            )
            if args.resume_from is not None:
                print(
                    f"RESUME checkpoint={args.resume_from} "
                    f"start_epoch={start_epoch} updates={updates}",
                    flush=True,
                )

        history: list[dict] = []
        if is_primary and start_epoch > 0:
            history_path = args.run_dir / "evals.json"
            if history_path.is_file():
                with history_path.open() as handle:
                    prior_history = json.load(handle)
                history = [
                    record
                    for record in prior_history
                    if int(record["epoch"]) < start_epoch
                ]
        stable_count = 0
        if history:
            stable_count = int(history[-1].get("stable_gate_count", 0))
        best_directional_score = -1.0
        for record in history:
            if (
                min(
                    record["arith_add_held"],
                    record["arith_sub_held"],
                    record["arith_sub1_held"],
                )
                >= args.learn_threshold
                and record["qgen_acc"] >= args.qgen_threshold
            ):
                best_directional_score = max(
                    best_directional_score,
                    float(record.get("directional_collapse_mean", -1.0)),
                )
        started = time.time()
        stop_training = False

        for epoch in range(start_epoch, args.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()
            optimized_sum = torch.zeros((), device=device)
            uniform_sum = torch.zeros((), device=device)
            for sequences, row_types in loader:
                sequences = sequences.to(device, non_blocking=True)
                row_types = row_types.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    logits = model(sequences[:, :-1])
                    optimized_loss, uniform_loss = mixed_loss(
                        logits, sequences, row_types, layout, args
                    )
                optimized_loss.backward()
                optimizer.step()
                scheduler.step()
                updates += 1
                optimized_sum += optimized_loss.detach()
                uniform_sum += uniform_loss.detach()

            if distributed:
                dist.all_reduce(optimized_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(uniform_sum, op=dist.ReduceOp.SUM)
            optimized_average = float(
                optimized_sum.item() / (steps_per_epoch * world_size)
            )
            uniform_average = float(
                uniform_sum.item() / (steps_per_epoch * world_size)
            )

            should_evaluate = (
                epoch % args.eval_every == 0 or epoch == args.epochs - 1
            )
            if should_evaluate:
                barrier(distributed)
                if is_primary:
                    core.eval()
                    retrieval = evaluate_retrieval(
                        core, device, bundle, args, use_bf16
                    )
                    arithmetic_train = evaluate_arithmetic_split(
                        core,
                        device,
                        bundle["arith_train_eval_rows"],
                        bundle["arith_train_eval_operation_ids"],
                        bundle["arith_train_eval_answers"],
                        args,
                        use_bf16,
                    )
                    arithmetic_held = evaluate_arithmetic_split(
                        core,
                        device,
                        bundle["arith_held_eval_rows"],
                        bundle["arith_held_eval_operation_ids"],
                        bundle["arith_held_eval_answers"],
                        args,
                        use_bf16,
                    )
                    record = {
                        "epoch": epoch,
                        "optimizer_updates": updates,
                        "optimized_loss": optimized_average,
                        "uniform_full_lm_loss": uniform_average,
                        "lr": optimizer.param_groups[0]["lr"],
                        **retrieval,
                    }
                    for operation_name in OP_NAMES:
                        record[f"arith_{operation_name}_train"] = arithmetic_train[
                            operation_name
                        ]
                        record[f"arith_{operation_name}_held"] = arithmetic_held[
                            operation_name
                        ]

                    held_minimum = min(arithmetic_held.values())
                    directional_values = [
                        record["q01_first"],
                        record["q02_first"],
                        record["q21_first"],
                    ]
                    directional_minimum = min(directional_values)
                    directional_mean = sum(directional_values) / len(
                        directional_values
                    )
                    gate_passed = (
                        held_minimum >= args.learn_threshold
                        and record["qgen_acc"] >= args.qgen_threshold
                        and directional_minimum >= args.collapse_threshold
                    )
                    stable_count = stable_count + 1 if gate_passed else 0
                    record["learned_and_correct_collapse_gate"] = gate_passed
                    record["stable_gate_count"] = stable_count
                    record["directional_collapse_min"] = directional_minimum
                    record["directional_collapse_mean"] = directional_mean
                    history.append(record)
                    atomic_json(args.run_dir / "evals.json", history)

                    if (
                        held_minimum >= args.learn_threshold
                        and record["qgen_acc"] >= args.qgen_threshold
                        and directional_mean > best_directional_score
                    ):
                        best_directional_score = directional_mean
                        save_checkpoint(
                            checkpoints / "best_learned_directional.pt",
                            core,
                            optimizer,
                            scheduler,
                            epoch,
                            updates,
                            record,
                        )
                        atomic_json(
                            args.run_dir / "best_learned_directional.json",
                            record,
                        )

                    if (
                        epoch % args.checkpoint_every == 0
                        or epoch == args.epochs - 1
                    ):
                        save_checkpoint(
                            checkpoints / f"ckpt_e{epoch}.pt",
                            core,
                            optimizer,
                            scheduler,
                            epoch,
                            updates,
                            record,
                        )

                    lengths = "/".join(
                        f"{record[f'qgen_len{length}_acc']:.3f}"
                        for length in range(
                            args.min_retrieval_len,
                            args.max_retrieval_len + 1,
                        )
                    )
                    print(
                        f"E{epoch:4d} U{updates:6d} "
                        f"loss={optimized_average:.4f} "
                        f"uniform_ce={uniform_average:.4f} "
                        "arith_tr="
                        f"{arithmetic_train['add']:.3f}/"
                        f"{arithmetic_train['sub']:.3f}/"
                        f"{arithmetic_train['sub1']:.3f} "
                        "arith_held="
                        f"{arithmetic_held['add']:.3f}/"
                        f"{arithmetic_held['sub']:.3f}/"
                        f"{arithmetic_held['sub1']:.3f} "
                        f"q01={record['q01_acc']:.3f}(f{record['q01_first']:.3f},o{record['q01_other']:.3f}) "
                        f"q02={record['q02_acc']:.3f}(f{record['q02_first']:.3f},o{record['q02_other']:.3f}) "
                        f"q21={record['q21_acc']:.3f}(f{record['q21_first']:.3f},o{record['q21_other']:.3f}) "
                        f"qgen={record['qgen_acc']:.3f} "
                        f"qgenL={lengths} stable={stable_count}/{args.stable_evals} "
                        f"elapsed={time.time() - started:.0f}s",
                        flush=True,
                    )
                    stop_training = (
                        args.early_stop_on_stable
                        and stable_count >= args.stable_evals
                    )

                stop_tensor = torch.tensor(
                    int(stop_training), device=device, dtype=torch.int32
                )
                if distributed:
                    dist.broadcast(stop_tensor, src=0)
                stop_training = bool(stop_tensor.item())
                barrier(distributed)
                if stop_training:
                    break

        if is_primary:
            completion = {
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "stopped_after_epoch": history[-1]["epoch"],
                "optimizer_updates": history[-1]["optimizer_updates"],
                "early_stopped_on_stable_gate": stop_training,
                "final_stable_gate_count": stable_count,
                "elapsed_seconds": time.time() - started,
            }
            atomic_json(args.run_dir / "training_complete.json", completion)
            print(
                f"TRAINING_COMPLETE elapsed={completion['elapsed_seconds']:.0f}s "
                f"early_stable_stop={stop_training}",
                flush=True,
            )
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
