"""GATK 4.5.0.0 ``LoglessPairHMM`` + ``PairHMMModel`` transition probs.

DP runs in the native ``logless_pair_hmm_core`` shared library when available
(ctypes releases the GIL → ThreadPool scales). Falls back to pure Python.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

# ---------------------------------------------------------------------------
# QualityUtils
# ---------------------------------------------------------------------------

MAX_QUAL = 254

_LN10 = math.log(10.0)
_INV_LN10 = 1.0 / _LN10

_QUAL_TO_ERROR_PROB_CACHE: List[float] = [
    math.pow(10.0, i / -10.0) for i in range(MAX_QUAL + 1)
]


def _cap_qual(qual: int) -> int:
    """Clamp an integer quality to the cache range [0, MAX_QUAL]."""
    if qual < 0:
        return 0
    if qual > MAX_QUAL:
        return MAX_QUAL
    return int(qual)


def qual_to_error_prob(qual: Union[int, float]) -> float:
    """10^(-qual/10).  Integer input uses the cache (capped to [0, MAX_QUAL]);
    float input is computed directly with pow (must be >= 0), like Java."""
    if isinstance(qual, float):
        if qual < 0.0:
            raise ValueError("qual must be >= 0.0 but got %r" % qual)
        return math.pow(10.0, qual / -10.0)
    return _QUAL_TO_ERROR_PROB_CACHE[_cap_qual(qual)]


def qual_to_prob(qual: Union[int, float]) -> float:
    """1 - 10^(-qual/10)."""
    return 1.0 - qual_to_error_prob(qual)


# ---------------------------------------------------------------------------
# MathUtils.approximateLog10SumLog10 (two-argument form)
# ---------------------------------------------------------------------------

_JACOBIAN_MAX_TOLERANCE = 8.0
_JACOBIAN_TABLE_STEP = 0.0001
_JACOBIAN_INV_STEP = 1.0 / _JACOBIAN_TABLE_STEP
_JACOBIAN_CACHE: List[float] = [
    math.log10(1.0 + math.pow(10.0, -k * _JACOBIAN_TABLE_STEP))
    for k in range(int(_JACOBIAN_MAX_TOLERANCE / _JACOBIAN_TABLE_STEP) + 1)
]


def _fast_round(d: float) -> int:
    return int(d + 0.5) if d > 0.0 else int(d - 0.5)


def approximate_log10_sum_log10(a: float, b: float) -> float:
    """MathUtils.approximateLog10SumLog10(a, b) with the Jacobian log table."""
    if a > b:
        a, b = b, a
    if a == -math.inf:
        return b
    diff = b - a
    if diff < _JACOBIAN_MAX_TOLERANCE:
        return b + _JACOBIAN_CACHE[_fast_round(diff * _JACOBIAN_INV_STEP)]
    return b


# ---------------------------------------------------------------------------
# PairHMMModel
# ---------------------------------------------------------------------------

TRANS_PROB_ARRAY_LENGTH = 6
MATCH_TO_MATCH = 0
INDEL_TO_MATCH = 1
MATCH_TO_INSERTION = 2
INSERTION_TO_INSERTION = 3
MATCH_TO_DELETION = 4
DELETION_TO_DELETION = 5

# Java-style aliases
matchToMatch = MATCH_TO_MATCH
indelToMatch = INDEL_TO_MATCH
matchToInsertion = MATCH_TO_INSERTION
insertionToInsertion = INSERTION_TO_INSERTION
matchToDeletion = MATCH_TO_DELETION
deletionToDeletion = DELETION_TO_DELETION


def _build_match_to_match_cache() -> List[float]:
    size = ((MAX_QUAL + 1) * (MAX_QUAL + 2)) >> 1
    log10_cache = [0.0] * size
    prob_cache = [0.0] * size
    offset = 0
    for i in range(MAX_QUAL + 1):
        for j in range(i + 1):
            log10_sum = approximate_log10_sum_log10(-0.1 * i, -0.1 * j)
            x = -min(1.0, math.pow(10.0, log10_sum))
            # Java Math.log1p(-1) == -Infinity (Python would raise)
            v = (-math.inf if x <= -1.0 else math.log1p(x) * _INV_LN10)
            log10_cache[offset + j] = v
            prob_cache[offset + j] = math.pow(10.0, v)
        offset += i + 1
    return prob_cache


_MATCH_TO_MATCH_PROB: List[float] = _build_match_to_match_cache()


def match_to_match_prob(ins_qual: int, del_qual: int) -> float:
    """Probability that neither an insertion nor a deletion happens."""
    if ins_qual <= del_qual:
        min_qual, max_qual = ins_qual, del_qual
    else:
        min_qual, max_qual = del_qual, ins_qual
    if min_qual < 0:
        raise ValueError(
            "quality cannot be negative: %d and %d" % (min_qual, max_qual))
    if max_qual > MAX_QUAL:
        return 1.0 - math.pow(
            10.0, approximate_log10_sum_log10(-0.1 * min_qual, -0.1 * max_qual))
    return _MATCH_TO_MATCH_PROB[((max_qual * (max_qual + 1)) >> 1) + min_qual]


def qual_to_trans_probs_single(ins_qual: int, del_qual: int, gcp: int,
                               dest: List[float] = None) -> List[float]:
    """Transition probabilities (length 6) for one read position."""
    if ins_qual < 0:
        raise ValueError("insert quality cannot less than 0: %d" % ins_qual)
    if del_qual < 0:
        raise ValueError("deletion quality cannot be less than 0: %d" % del_qual)
    if gcp < 0:
        raise ValueError("gcp cannot be less than 0: %d" % gcp)
    if dest is None:
        dest = [0.0] * TRANS_PROB_ARRAY_LENGTH
    dest[MATCH_TO_MATCH] = match_to_match_prob(ins_qual, del_qual)
    dest[MATCH_TO_INSERTION] = qual_to_error_prob(ins_qual)
    dest[MATCH_TO_DELETION] = qual_to_error_prob(del_qual)
    dest[INDEL_TO_MATCH] = qual_to_prob(gcp)
    dest[INSERTION_TO_INSERTION] = dest[DELETION_TO_DELETION] = qual_to_error_prob(gcp)
    return dest


def qual_to_trans_probs(ins_quals: Sequence[int],
                        del_quals: Sequence[int],
                        gcps: Sequence[int]) -> List[List[float]]:
    """Transition matrix of shape [read_len + 1][6].

    Row 0 is left all-zero; row i (1..read_len) holds the transitions for read
    base i-1, as in ``PairHMMModel.qualToTransProbs``.
    """
    read_len = len(ins_quals)
    if len(del_quals) != read_len:
        raise ValueError(
            "deletion quality array length does not match insert quality array "
            "length: %d != %d" % (read_len, len(del_quals)))
    if len(gcps) != read_len:
        raise ValueError(
            "gcp array length does not match insert quality array length: "
            "%d != %d" % (read_len, len(gcps)))
    dest = [[0.0] * TRANS_PROB_ARRAY_LENGTH for _ in range(read_len + 1)]
    for i in range(read_len):
        qual_to_trans_probs_single(
            int(ins_quals[i]), int(del_quals[i]), int(gcps[i]), dest[i + 1])
    return dest


# ---------------------------------------------------------------------------
# LoglessPairHMM
# ---------------------------------------------------------------------------

INITIAL_CONDITION = math.pow(2.0, 1020)
INITIAL_CONDITION_LOG10 = math.log10(INITIAL_CONDITION)
TRISTATE_CORRECTION = 3.0

_N = ord("N")

BasesLike = Union[bytes, bytearray, str, Sequence[int], np.ndarray]

_CORE_SO = Path(__file__).resolve().parent / "logless_pair_hmm_core.so"
_CORE_C = Path(__file__).resolve().parent / "logless_pair_hmm_core.c"
_lib: Optional[ctypes.CDLL] = None


def _ensure_core_lib() -> Optional[ctypes.CDLL]:
    """Load (and if needed compile) the native PairHMM core."""
    global _lib
    if _lib is not None:
        return _lib
    if not _CORE_SO.is_file() and _CORE_C.is_file():
        try:
            subprocess.run(
                [
                    "gcc",
                    "-O3",
                    "-ffast-math",
                    "-shared",
                    "-fPIC",
                    "-o",
                    str(_CORE_SO),
                    str(_CORE_C),
                    "-lm",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
    if not _CORE_SO.is_file():
        return None
    lib = ctypes.CDLL(str(_CORE_SO))
    lib.logless_pairhmm.argtypes = [
        ctypes.c_char_p,  # hap
        ctypes.c_int,
        ctypes.c_char_p,  # read
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),  # prior_match
        ctypes.POINTER(ctypes.c_double),  # prior_mismatch
        ctypes.POINTER(ctypes.c_double),  # transition flat
        ctypes.c_int,  # hap_start_index
    ]
    lib.logless_pairhmm.restype = ctypes.c_double
    _lib = lib
    return _lib


def _to_bytes(bases: BasesLike) -> bytes:
    if isinstance(bases, bytes):
        return bases
    if isinstance(bases, bytearray):
        return bytes(bases)
    if isinstance(bases, str):
        return bases.encode("ascii")
    if isinstance(bases, np.ndarray):
        return bases.astype(np.uint8, copy=False).tobytes()
    return bytes(int(b) & 0xFF for b in bases)


def _to_byte_list(bases: BasesLike) -> List[int]:
    return list(_to_bytes(bases))


def transition_matrix_flat(
    ins_quals: Sequence[int],
    del_quals: Sequence[int],
    gcps: Sequence[int],
) -> np.ndarray:
    """Row-major float64 transition matrix shape (read_len+1, 6)."""
    read_len = len(ins_quals)
    dest = np.zeros((read_len + 1, TRANS_PROB_ARRAY_LENGTH), dtype=np.float64)
    for i in range(read_len):
        iq = int(ins_quals[i])
        dq = int(del_quals[i])
        g = int(gcps[i])
        dest[i + 1, MATCH_TO_MATCH] = match_to_match_prob(iq, dq)
        dest[i + 1, MATCH_TO_INSERTION] = _QUAL_TO_ERROR_PROB_CACHE[
            iq if 0 <= iq <= MAX_QUAL else (0 if iq < 0 else MAX_QUAL)
        ]
        dest[i + 1, MATCH_TO_DELETION] = _QUAL_TO_ERROR_PROB_CACHE[
            dq if 0 <= dq <= MAX_QUAL else (0 if dq < 0 else MAX_QUAL)
        ]
        dest[i + 1, INDEL_TO_MATCH] = 1.0 - _QUAL_TO_ERROR_PROB_CACHE[
            g if 0 <= g <= MAX_QUAL else (0 if g < 0 else MAX_QUAL)
        ]
        e_gcp = _QUAL_TO_ERROR_PROB_CACHE[
            g if 0 <= g <= MAX_QUAL else (0 if g < 0 else MAX_QUAL)
        ]
        dest[i + 1, INSERTION_TO_INSERTION] = e_gcp
        dest[i + 1, DELETION_TO_DELETION] = e_gcp
    return dest


def prior_vectors_from_quals(read_quals: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Match / mismatch emission probs per read base (float64)."""
    n = len(read_quals)
    match = np.empty(n, dtype=np.float64)
    mismatch = np.empty(n, dtype=np.float64)
    err = _QUAL_TO_ERROR_PROB_CACHE
    inv3 = 1.0 / TRISTATE_CORRECTION
    for i, q in enumerate(read_quals):
        qi = int(q)
        if qi < 0:
            qi = 0
        elif qi > MAX_QUAL:
            qi = MAX_QUAL
        e = err[qi]
        match[i] = 1.0 - e
        mismatch[i] = e * inv3
    return match, mismatch


def compute_read_likelihood_given_haplotype_log10(
        haplotype_bases: BasesLike,
        read_bases: BasesLike,
        read_quals: Sequence[int],
        insertion_gop: Sequence[int],
        deletion_gop: Sequence[int],
        overall_gcp: Sequence[int],
        hap_start_index: int = 0,
        transition: Union[List[List[float]], np.ndarray, None] = None,
        prior_match: Optional[np.ndarray] = None,
        prior_mismatch: Optional[np.ndarray] = None,
) -> float:
    """log10 P(read | haplotype) using the GATK LoglessPairHMM recursion.

    Prefers the native C core; falls back to pure Python.
    """
    hap_b = _to_bytes(haplotype_bases)
    read_b = _to_bytes(read_bases)
    hap_len = len(hap_b)
    read_len = len(read_b)

    if hap_len == 0:
        raise ValueError("haplotype must be non-empty")
    if not (len(read_quals) == len(insertion_gop) == len(deletion_gop)
            == len(overall_gcp) == read_len):
        raise ValueError("read qualities arrays must match read length")
    if hap_start_index < 0 or hap_start_index > hap_len:
        raise ValueError("hap_start_index out of range")

    if transition is None:
        trans = transition_matrix_flat(insertion_gop, deletion_gop, overall_gcp)
    elif isinstance(transition, np.ndarray):
        trans = np.ascontiguousarray(transition, dtype=np.float64)
    else:
        trans = np.asarray(transition, dtype=np.float64)

    if prior_match is None or prior_mismatch is None:
        prior_match, prior_mismatch = prior_vectors_from_quals(read_quals)
    else:
        prior_match = np.ascontiguousarray(prior_match, dtype=np.float64)
        prior_mismatch = np.ascontiguousarray(prior_mismatch, dtype=np.float64)

    lib = _ensure_core_lib()
    if lib is not None:
        return float(
            lib.logless_pairhmm(
                hap_b,
                hap_len,
                read_b,
                read_len,
                prior_match.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                prior_mismatch.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                trans.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(hap_start_index),
            )
        )

    return _compute_python(
        hap_b, read_b, prior_match, prior_mismatch, trans, hap_start_index
    )


def compute_read_likelihoods_vs_haplotypes(
    haplotype_bases_list: Sequence[BasesLike],
    read_bases: BasesLike,
    read_quals: Sequence[int],
    insertion_gop: Sequence[int],
    deletion_gop: Sequence[int],
    overall_gcp: Sequence[int],
) -> List[float]:
    """Score one read against many haplotypes (shared transition/priors)."""
    read_b = _to_bytes(read_bases)
    trans = transition_matrix_flat(insertion_gop, deletion_gop, overall_gcp)
    prior_match, prior_mismatch = prior_vectors_from_quals(read_quals)
    out: List[float] = []
    for hb in haplotype_bases_list:
        out.append(
            compute_read_likelihood_given_haplotype_log10(
                hb,
                read_b,
                read_quals,
                insertion_gop,
                deletion_gop,
                overall_gcp,
                hap_start_index=0,
                transition=trans,
                prior_match=prior_match,
                prior_mismatch=prior_mismatch,
            )
        )
    return out


def _compute_python(
    hap_b: bytes,
    read_b: bytes,
    prior_match: np.ndarray,
    prior_mismatch: np.ndarray,
    trans: np.ndarray,
    hap_start_index: int,
) -> float:
    hap = hap_b
    read = read_b
    hap_len = len(hap)
    read_len = len(read)
    padded_hap_len = hap_len + 1
    initial_value = INITIAL_CONDITION / hap_len

    match_prev = [0.0] * padded_hap_len
    ins_prev = [0.0] * padded_hap_len
    del_prev = [initial_value] * padded_hap_len
    match_cur = [0.0] * padded_hap_len
    ins_cur = [0.0] * padded_hap_len
    del_cur = [0.0] * padded_hap_len

    j_start = hap_start_index + 1

    for i in range(1, read_len + 1):
        x = read[i - 1]
        p_match = float(prior_match[i - 1])
        p_mismatch = float(prior_mismatch[i - 1])
        t = trans[i]
        m2m = float(t[MATCH_TO_MATCH])
        i2m = float(t[INDEL_TO_MATCH])
        m2i = float(t[MATCH_TO_INSERTION])
        i2i = float(t[INSERTION_TO_INSERTION])
        m2d = float(t[MATCH_TO_DELETION])
        d2d = float(t[DELETION_TO_DELETION])

        for j in range(padded_hap_len):
            match_cur[j] = 0.0
            ins_cur[j] = 0.0
            del_cur[j] = 0.0

        for j in range(j_start, padded_hap_len):
            y = hap[j - 1]
            prior = p_match if (x == y or x == _N or y == _N) else p_mismatch
            match_cur[j] = prior * (
                match_prev[j - 1] * m2m
                + ins_prev[j - 1] * i2m
                + del_prev[j - 1] * i2m
            )
            ins_cur[j] = match_prev[j] * m2i + ins_prev[j] * i2i
            del_cur[j] = match_cur[j - 1] * m2d + del_cur[j - 1] * d2d

        match_prev, match_cur = match_cur, match_prev
        ins_prev, ins_cur = ins_cur, ins_prev
        del_prev, del_cur = del_cur, del_prev

    final_sum = 0.0
    for j in range(1, padded_hap_len):
        final_sum += match_prev[j] + ins_prev[j]

    if final_sum <= 0.0:
        return -math.inf
    return math.log10(final_sum) - INITIAL_CONDITION_LOG10


if __name__ == "__main__":
    # Smoke tests
    tr = qual_to_trans_probs([45] * 4, [45] * 4, [10] * 4)
    assert len(tr) == 5 and len(tr[0]) == 6
    assert abs(tr[1][MATCH_TO_MATCH] + tr[1][MATCH_TO_INSERTION]
               + tr[1][MATCH_TO_DELETION] - 1.0) < 1e-3

    seq = b"ACGTACGTAC"
    n = len(seq)
    quals = [40] * n
    ins = [45] * n
    dele = [45] * n
    gcp = [10] * n

    same = compute_read_likelihood_given_haplotype_log10(
        seq, seq, quals, ins, dele, gcp)
    print("identical read/hap  log10 L = %.6f" % same)
    # The free-start deletion row carries INITIAL_CONDITION / hap_len, so an
    # exact match scores ~ log10(P(indelToMatch) / hap_len) = log10(0.9 / 10),
    # i.e. about -1.046 (this is the expected GATK behaviour, not near 0).
    expected = math.log10(qual_to_prob(10) / n) + 10 * math.log10(
        qual_to_prob(40) * match_to_match_prob(45, 45)) / 1.0
    assert abs(same - expected) < 0.01, (same, expected)
    assert same < 0.0

    mm = bytearray(seq)
    mm[5] = ord("T") if mm[5] != ord("T") else ord("A")
    mismatch = compute_read_likelihood_given_haplotype_log10(
        bytes(mm), seq, quals, ins, dele, gcp)
    print("one mismatch        log10 L = %.6f" % mismatch)
    assert mismatch < same - 2.0

    # read embedded in a longer haplotype: still high
    longer = b"GGGG" + seq + b"TTTT"
    emb = compute_read_likelihood_given_haplotype_log10(
        longer, seq, quals, ins, dele, gcp)
    print("embedded in longer  log10 L = %.6f" % emb)
    assert emb < 0.5

    print("OK")
