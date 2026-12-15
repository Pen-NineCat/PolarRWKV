"""Algorithmic state-tracking and dynamic-overwrite benchmarks for PolarRWKV-7.

Provides three deterministic, zero-download tasks designed to directly test RWKV-7's
signature fast-weight mechanisms — selective Delta-Rule erasure (``I - a k k^T``),
negative-eigenvalue Householder reflections (``a > 1``), orthogonal multi-key storage,
and OOD length extrapolation:

  1. ``parity``          : Running 1-bit parity / toggle (TC^0 litmus test; needs eig = -1).
  2. ``keyed_flipflop``  : Multi-key selective SET / FLIP / NOOP / QUERY over M registers
                           (tests key orthogonality + overwrite a~1 + Householder flip a~2).
  3. ``mqar_overwrite``  : Dynamic multi-query associative recall where keys are repeatedly
                           overwritten with new values before querying (separates Delta-Rule
                           erasure from additive fast weights via first-write vs overwritten masks).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class StateTaskSplit:
    """Self-contained tensor split compatible with ``PolarRWKV7LM.calibrate()``."""

    task_name: str
    seq_len: int
    vocab_size: int
    chance_acc: float
    inputs: Tensor          # [N, L] long
    targets: Tensor         # [N, L] long
    valid_mask: Tensor      # [N, L] bool
    target_mask: Tensor     # [N, L] bool
    meta_masks: dict[str, Tensor] = field(default_factory=dict)


def generate_parity_split(
    n_samples: int,
    seq_len: int,
    *,
    seed: int = 0,
    min_flip_prob: float = 0.25,
    max_flip_prob: float = 0.75,
) -> StateTaskSplit:
    """Generate running parity sequences.

    Tokens: ``0=PAD, 1=NOOP(0), 2=FLIP(1)``.
    Target at every position ``t`` is ``1`` (even parity) or ``2`` (odd parity) after
    consuming ``inputs[0..t]``.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    p_flip = torch.empty((n_samples, 1)).uniform_(min_flip_prob, max_flip_prob, generator=gen)
    flips = (torch.rand((n_samples, seq_len), generator=gen) < p_flip).long()
    inputs = flips + 1  # 1=NOOP, 2=FLIP
    parity = torch.cumsum(flips, dim=1) % 2
    targets = parity + 1  # 1=even, 2=odd
    valid_mask = torch.ones((n_samples, seq_len), dtype=torch.bool)
    target_mask = torch.ones((n_samples, seq_len), dtype=torch.bool)

    q_start = (3 * seq_len) // 4
    last_q = torch.zeros((n_samples, seq_len), dtype=torch.bool)
    last_q[:, q_start:] = True
    on_flip = flips == 1
    on_noop = flips == 0

    return StateTaskSplit(
        task_name="parity",
        seq_len=seq_len,
        vocab_size=3,
        chance_acc=0.5,
        inputs=inputs,
        targets=targets,
        valid_mask=valid_mask,
        target_mask=target_mask,
        meta_masks={
            "last_quarter": last_q,
            "on_flip": on_flip,
            "on_noop": on_noop,
        },
    )


def generate_keyed_flipflop_split(
    n_samples: int,
    seq_len: int,
    *,
    n_keys: int = 4,
    seed: int = 0,
) -> StateTaskSplit:
    """Generate multi-key selective SET / FLIP / NOOP / QUERY sequences.

    Token IDs (``vocab_size = 2 + 4 * n_keys``):
      - ``0``                       : PAD
      - ``1``                       : NOOP
      - ``2 .. 2 + M - 1``          : SET0(k)
      - ``2 + M .. 2 + 2M - 1``     : SET1(k)
      - ``2 + 2M .. 2 + 3M - 1``    : FLIP(k)
      - ``2 + 3M .. 2 + 4M - 1``    : QUERY(k)

    At every ``QUERY(k)`` position, target is ``1`` if ``reg[k] == 0`` else ``2``.
    Tracks ``query_after_set`` vs ``query_after_flip`` (register flipped >= 1 times
    since its last SET) to isolate Delta overwrite vs Householder reflection.
    """
    M = int(n_keys)
    if seq_len <= M + 2:
        raise ValueError(f"seq_len ({seq_len}) must exceed n_keys + 2 ({M + 2})")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    tok_noop = 1
    base_set0 = 2
    base_set1 = 2 + M
    base_flip = 2 + 2 * M
    base_query = 2 + 3 * M
    vocab_size = 2 + 4 * M

    inputs = torch.zeros((n_samples, seq_len), dtype=torch.long)
    targets = torch.zeros((n_samples, seq_len), dtype=torch.long)
    valid_mask = torch.ones((n_samples, seq_len), dtype=torch.bool)
    target_mask = torch.zeros((n_samples, seq_len), dtype=torch.bool)
    q_after_set = torch.zeros((n_samples, seq_len), dtype=torch.bool)
    q_after_flip = torch.zeros((n_samples, seq_len), dtype=torch.bool)

    for i in range(n_samples):
        regs = [0] * M
        flipped_since_set = [False] * M

        # Phase 1: initialize every register in random order
        perm = torch.randperm(M, generator=gen).tolist()
        init_bits = torch.randint(0, 2, (M,), generator=gen).tolist()
        for t, k in enumerate(perm):
            bit = init_bits[t]
            regs[k] = bit
            flipped_since_set[k] = False
            inputs[i, t] = (base_set1 if bit == 1 else base_set0) + k

        # Phase 2: interleaved NOOP (0.20), SET (0.20), FLIP (0.35), QUERY (0.25)
        u_ops = torch.rand((seq_len - M,), generator=gen).tolist()
        ks = torch.randint(0, M, (seq_len - M,), generator=gen).tolist()
        bits = torch.randint(0, 2, (seq_len - M,), generator=gen).tolist()
        for offset, (u, k, bit) in enumerate(zip(u_ops, ks, bits)):
            t = M + offset
            # Ensure at least one query near the tail
            if t == seq_len - 1 and not bool(target_mask[i].any().item()):
                u = 0.99
            if u < 0.20:
                inputs[i, t] = tok_noop
            elif u < 0.40:
                regs[k] = bit
                flipped_since_set[k] = False
                inputs[i, t] = (base_set1 if bit == 1 else base_set0) + k
            elif u < 0.75:
                regs[k] = 1 - regs[k]
                flipped_since_set[k] = True
                inputs[i, t] = base_flip + k
            else:
                inputs[i, t] = base_query + k
                targets[i, t] = 1 + regs[k]
                target_mask[i, t] = True
                if flipped_since_set[k]:
                    q_after_flip[i, t] = True
                else:
                    q_after_set[i, t] = True

    return StateTaskSplit(
        task_name="keyed_flipflop",
        seq_len=seq_len,
        vocab_size=vocab_size,
        chance_acc=0.5,
        inputs=inputs,
        targets=targets,
        valid_mask=valid_mask,
        target_mask=target_mask,
        meta_masks={
            "query_after_set": q_after_set,
            "query_after_flip": q_after_flip,
        },
    )


def generate_mqar_overwrite_split(
    n_samples: int,
    seq_len: int,
    *,
    n_keys: int = 16,
    n_values: int = 16,
    n_noise: int = 8,
    active_keys: int | None = None,
    seed: int = 0,
) -> StateTaskSplit:
    """Generate dynamic Key-Value Overwrite Multi-Query Associative Recall sequences.

    Token IDs (``vocab_size = 3 + K + V + N``):
      - ``0``                     : PAD
      - ``1``                     : WRITE_OP  (3-token event: ``[WRITE_OP, KEY(k), VAL(v)]``)
      - ``2``                     : QUERY_OP  (2-token event: ``[QUERY_OP, KEY(k)]``)
      - ``3 .. 3 + K - 1``        : KEY(0..K-1)
      - ``3 + K .. 3 + K + V - 1``: VAL(0..V-1)
      - ``3 + K + V .. end``      : NOISE(0..N-1)

    At the ``KEY(k)`` position of each ``[QUERY_OP, KEY(k)]`` event, ``target_mask`` is True
    and ``targets`` holds the **most recent** ``VAL(v)`` token written to key ``k``.
    Tracks ``query_first_write`` (key written once) vs ``query_overwritten`` (key overwritten
    with a strictly different value >= 1 times).
    """
    K, V, N_noise = int(n_keys), int(n_values), int(n_noise)
    if seq_len < 24:
        raise ValueError(f"seq_len ({seq_len}) must be >= 24 for mqar_overwrite")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    tok_write = 1
    tok_query = 2
    base_key = 3
    base_val = 3 + K
    base_noise = 3 + K + V
    vocab_size = 3 + K + V + N_noise

    n_active = int(active_keys) if active_keys is not None else min(K, max(4, min(K, seq_len // 16)))

    inputs = torch.zeros((n_samples, seq_len), dtype=torch.long)
    targets = torch.zeros((n_samples, seq_len), dtype=torch.long)
    valid_mask = torch.ones((n_samples, seq_len), dtype=torch.bool)
    target_mask = torch.zeros((n_samples, seq_len), dtype=torch.bool)
    q_first = torch.zeros((n_samples, seq_len), dtype=torch.bool)
    q_overwritten = torch.zeros((n_samples, seq_len), dtype=torch.bool)

    for i in range(n_samples):
        chosen_keys = torch.randperm(K, generator=gen)[:n_active].tolist()
        kv_store: dict[int, int] = {}
        write_cnt: dict[int, int] = {}

        t = 0
        # Initial writes for active keys (leaving plenty of room for overwrites & queries)
        n_init = min(n_active, max(2, seq_len // 9))
        for k in chosen_keys[:n_init]:
            if t + 3 > seq_len - 2:
                break
            v = int(torch.randint(0, V, (1,), generator=gen).item())
            inputs[i, t] = tok_write
            inputs[i, t + 1] = base_key + k
            inputs[i, t + 2] = base_val + v
            kv_store[k] = v
            write_cnt[k] = 1
            t += 3

        # Interleaved overwrites, fresh writes, distractors, and queries
        while t < seq_len:
            rem = seq_len - t
            written_keys = list(kv_store.keys())
            u = float(torch.rand((1,), generator=gen).item())

            if rem >= 3 and u < 0.38:
                # Prefer overwriting an already-written key with a DIFFERENT value (75%)
                if written_keys and (len(written_keys) >= n_active or float(torch.rand((1,), generator=gen).item()) < 0.75):
                    k = written_keys[int(torch.randint(0, len(written_keys), (1,), generator=gen).item())]
                    old_v = kv_store[k]
                    v = (old_v + 1 + int(torch.randint(0, max(1, V - 1), (1,), generator=gen).item())) % V
                    write_cnt[k] += 1
                else:
                    unwritten = [ck for ck in chosen_keys if ck not in kv_store]
                    k = unwritten[int(torch.randint(0, len(unwritten), (1,), generator=gen).item())]
                    v = int(torch.randint(0, V, (1,), generator=gen).item())
                    write_cnt[k] = 1
                inputs[i, t] = tok_write
                inputs[i, t + 1] = base_key + k
                inputs[i, t + 2] = base_val + v
                kv_store[k] = v
                t += 3
            elif rem >= 2 and written_keys and (u < 0.74 or (rem == 2 and not bool(target_mask[i].any().item()))):
                # Query a key (slight preference for overwritten keys when available)
                over_keys = [k for k in written_keys if write_cnt[k] >= 2]
                if over_keys and float(torch.rand((1,), generator=gen).item()) < 0.65:
                    k = over_keys[int(torch.randint(0, len(over_keys), (1,), generator=gen).item())]
                else:
                    k = written_keys[int(torch.randint(0, len(written_keys), (1,), generator=gen).item())]
                inputs[i, t] = tok_query
                inputs[i, t + 1] = base_key + k
                targets[i, t + 1] = base_val + kv_store[k]
                target_mask[i, t + 1] = True
                if write_cnt[k] >= 2:
                    q_overwritten[i, t + 1] = True
                else:
                    q_first[i, t + 1] = True
                t += 2
            else:
                inputs[i, t] = base_noise + int(torch.randint(0, N_noise, (1,), generator=gen).item())
                t += 1

    return StateTaskSplit(
        task_name="mqar_overwrite",
        seq_len=seq_len,
        vocab_size=vocab_size,
        chance_acc=1.0 / float(V),
        inputs=inputs,
        targets=targets,
        valid_mask=valid_mask,
        target_mask=target_mask,
        meta_masks={
            "query_first_write": q_first,
            "query_overwritten": q_overwritten,
        },
    )


def build_state_task_splits(
    task: str,
    *,
    train_len: int | None = None,
    eval_lens: list[int] | None = None,
    n_train: int = 8192,
    n_eval: int = 512,
    seed: int = 0,
    n_keys: int | None = None,
    n_values: int = 16,
) -> tuple[StateTaskSplit, dict[int, StateTaskSplit]]:
    """Build deterministic training split + multi-length ID/OOD evaluation splits."""
    if task == "parity":
        L_tr = int(train_len) if train_len is not None else 64
        L_evs = list(eval_lens) if eval_lens is not None else [L_tr, L_tr * 2, L_tr * 4]
        tr = generate_parity_split(n_train, L_tr, seed=seed * 1009 + 11)
        evs = {
            L: generate_parity_split(n_eval, L, seed=seed * 1009 + 101 + L)
            for L in L_evs
        }
        return tr, evs

    if task == "keyed_flipflop":
        L_tr = int(train_len) if train_len is not None else 128
        L_evs = list(eval_lens) if eval_lens is not None else [L_tr, L_tr * 2, L_tr * 4]
        M = int(n_keys) if n_keys is not None else 4
        tr = generate_keyed_flipflop_split(n_train, L_tr, n_keys=M, seed=seed * 1009 + 23)
        evs = {
            L: generate_keyed_flipflop_split(n_eval, L, n_keys=M, seed=seed * 1009 + 203 + L)
            for L in L_evs
        }
        return tr, evs

    if task == "mqar_overwrite":
        L_tr = int(train_len) if train_len is not None else 128
        L_evs = list(eval_lens) if eval_lens is not None else [L_tr, L_tr * 2, L_tr * 4]
        K = int(n_keys) if n_keys is not None else 16
        tr = generate_mqar_overwrite_split(
            n_train, L_tr, n_keys=K, n_values=n_values, seed=seed * 1009 + 37
        )
        evs = {
            L: generate_mqar_overwrite_split(
                n_eval, L, n_keys=K, n_values=n_values, seed=seed * 1009 + 307 + L
            )
            for L in L_evs
        }
        return tr, evs

    raise ValueError(f"unknown state task: {task!r}")
