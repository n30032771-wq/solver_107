import gc
import numpy as np
import pysam
import os
from typing import Dict, List, Set, Tuple, Any, Optional, Sequence, Mapping
import logging
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import math
from scipy.special import gammaln
from collections import defaultdict

logger = logging.getLogger(__name__)

from gatk_hc.assembly_regions import AssemblyRegionResult
from gatk_hc.events import Event, get_overlapping_events
from gatk_hc.genotyping import (
    SPAN_DEL,
    SiteKey,
    _INFORMATIVE_READ_OVERLAP_MARGIN,
    _afc_pseudocounts,
    _allele_frequency_calculator_diploid,
    _apply_contamination_downsampling,
    _diploid_gls_from_read_allele_ll,
    _log10sumexp,
    _merge_alleles_at_locus,
    _most_likely_alt_indices,
    _subset_diploid_gls,
)

def get_region_cnt(active_probs, threshold):
    bf_pos = -1
    cnt = 0
    for pos, prob in active_probs:
        if prob < threshold:
            continue
        if pos != bf_pos + 1:
            cnt += 1
        bf_pos = pos
    return cnt
        
        
def get_region_and_padding(active_probs, threshold):
    """
    Active-region size bounds (and a fallback padding) from this round's
    activity profile alone — no truth, no mutations, no fixed 275/255.

    max/min_assembly_region_size follow the observed active spans (clamped to
    HC-legal bounds). Padding is derived from the median active-span length and
    the median gap between neighbouring active spans: enough flank to cover a
    typical event neighbourhood, but not the old ``max_size//2 + 100`` rule that
    pushed every dense round to ~255-495 bp. When ``assembly_tuning`` later
    supplies a BAM/reference-based padding, the miner overwrites this fallback.
    """
    region_list = []
    bf_pos = -1
    for pos, prob in active_probs:
        if prob < threshold:
            continue
        if len(region_list) == 0 or bf_pos + 1 != pos:
            region_list.append([pos, pos + 1])
        elif bf_pos + 1 == pos:
            region_list[-1][1] = pos + 1
        bf_pos = pos

    if not region_list:
        return {"max_region_size": 100, "min_region_size": 10, "padding": 100}

    lengths = [region[1] - region[0] for region in region_list]
    max_size = max(lengths) + 1
    min_size = min(lengths) - 1
    max_size = max(min(max_size, 950), 100)
    min_size = max(min(min_size, 295), 10)

    # Median active span and median inter-region gap → adaptive fallback padding.
    lengths_sorted = sorted(lengths)
    mid = len(lengths_sorted) // 2
    median_span = lengths_sorted[mid] if len(lengths_sorted) % 2 else (
        lengths_sorted[mid - 1] + lengths_sorted[mid]
    ) / 2.0
    gaps = [
        region_list[i][0] - region_list[i - 1][1]
        for i in range(1, len(region_list))
        if region_list[i][0] > region_list[i - 1][1]
    ]
    if gaps:
        gaps_sorted = sorted(gaps)
        gmid = len(gaps_sorted) // 2
        median_gap = gaps_sorted[gmid] if len(gaps_sorted) % 2 else (
            gaps_sorted[gmid - 1] + gaps_sorted[gmid]
        ) / 2.0
    else:
        median_gap = float(median_span)
    # Half a typical span, plus a slice of the quiet gap between events; clamp
    # to the validator's 30-500 window (assembly_tuning uses the same band).
    padding = int(round(0.5 * median_span + 0.25 * min(median_gap, 200.0)))
    padding = max(30, min(500, padding))
    return {"max_region_size": max_size, "min_region_size": min_size, "padding": padding}


# ── Pass 1: collect alt positions (no quality filter) ────────────────────────

def _build_qual_tables(n: int = 255):
    err = [0.0] * n
    prob = [0.0] * n
    for q in range(n):
        e = -0.1 * q
        err[q] = e
        ep = 10.0 ** e
        prob[q] = float("-inf") if ep >= 1.0 else math.log10(1.0 - ep)
    return err, prob

def _log10_sum(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a + math.log10(1.0 + 10.0 ** (b - a))

def _nonref_posterior_ploidy2_fast(gl0: float, gl1: float, gl2: float,
                                   c0: float, c1: float, c2: float) -> float:
    if gl0 >= gl1 and gl0 >= gl2:
        return 0.0
    u0 = gl0 + c0
    u1 = gl1 + c1
    u2 = gl2 + c2
    if u0 >= u1 and u0 >= u2:
        return 0.0
    m = u0 if u0 >= u1 and u0 >= u2 else (u1 if u1 >= u2 else u2)
    e0 = 10.0 ** (u0 - m)
    e1 = 10.0 ** (u1 - m)
    e2 = 10.0 ** (u2 - m)
    return 1.0 - e0 / (e0 + e1 + e2)

def _make_posterior_consts(snp_heter: float, het_stdev: float = 0.01):
    ref_pseudo = snp_heter / (het_stdev * het_stdev)
    snp_pseudo = snp_heter * ref_pseudo
    inv_ln10 = 1.0 / _LN10
    ln2 = math.log(2.0)
    c0 = (gammaln(snp_pseudo) + gammaln(2.0 + ref_pseudo)) * inv_ln10
    c1 = (ln2 + gammaln(1.0 + snp_pseudo) + gammaln(1.0 + ref_pseudo)) * inv_ln10
    c2 = (gammaln(2.0 + snp_pseudo) + gammaln(ref_pseudo)) * inv_ln10
    return c0, c1, c2

def _get_prob_fast(acc: Dict[int, List[float]], snp_heter: float) -> Dict[int, float]:
    ply = _LOG10_PLY
    c0, c1, c2 = _make_posterior_consts(snp_heter)
    raw: Dict[int, float] = {}
    for pos0, a in acc.items():
        rc = a[3]
        if rc <= 0:
            continue
        denom = rc * ply
        prob = _nonref_posterior_ploidy2_fast(
            a[0] - denom, a[1] - denom, a[2] - denom, c0, c1, c2,
        )
        if prob > 0.0:
            raw[pos0] = prob
    return raw

# pysam CIGAR ints  (cigartuples == (op, length))
_M, _I, _D, _N, _S = 0, 1, 2, 3, 4
_EQ, _X = 7, 8
_MATCH_OPS = (_M, _EQ, _X)

_QUAL_ERR_LOG10, _QUAL_PROB_LOG10 = _build_qual_tables()
_LOG10_ONE_THIRD = math.log10(1.0 / 3.0)
_LOG10_PLY = math.log10(2.0)  # ploidy = 2

_LOG10_ONE_THIRD = math.log10(1.0 / 3.0)
_LN10 = math.log(10.0)
_REF_MODEL_DELETION_QUAL = 30   # ReferenceConfidenceModel.REF_MODEL_DELETION_QUAL
_PYSAM_CIGAR_OPS = "MIDNSHP=X"
_BAND_PASS_MAX_FILTER_SIZE = 50
_BAND_PASS_DEFAULT_SIGMA   = 17.0
_BAND_PASS_MIN_PROB_TO_KEEP = 1e-5

def _base_ne_ref(base: str, ref_b: str) -> bool:
    """Case-insensitive inequality without allocating .upper() strings."""
    if base == ref_b:
        return False
    # ASCII fold A-Z → a-z
    b = ord(base) | 0x20
    r = ord(ref_b) | 0x20
    return b != r

# def _pass1_chunk(start: int, end: int) -> Set[int]:
#     reads = _W_READS
#     reference = _W_REF
#     ref_start = _W_REF_START
#     ref_len = len(reference)
#     local_alt: Set[int] = set()

#     for read in reads[start:end]:
#         if read.is_unmapped or read.reference_start is None or read.query_sequence is None:
#             continue
#         cigar = read.cigartuples
#         if cigar is None:
#             continue
#         if read.is_secondary or read.is_supplementary:
#             continue
#         if read.is_duplicate or read.is_qcfail:
#             continue
#         if read.mapping_quality == 255:
#             continue

#         seq = read.query_sequence
#         seq_len = len(seq)
#         qpos = 0
#         ref_pos0 = int(read.reference_start)
#         n_ops = len(cigar)

#         for i, (op, length) in enumerate(cigar):
#             if op in _MATCH_OPS:
#                 before_ins = before_del = False
#                 after_del = False
#                 if i + 1 < n_ops:
#                     nxt = cigar[i + 1][0]
#                     if nxt == _I:
#                         before_ins = True
#                     elif nxt == _D:
#                         before_del = True
#                 if i - 1 >= 0:
#                     prev = cigar[i - 1][0]
#                     if prev == _D:
#                         after_del = True
#                 last = length - 1
#                 for off in range(length):
#                     if qpos >= seq_len:
#                         break
#                     pos0 = ref_pos0 + off
#                     idx = pos0 - ref_start
#                     if 0 <= idx < ref_len:
#                         if _base_ne_ref(seq[qpos], reference[idx]) or (
#                             off == last and (before_ins or before_del)
#                         ):
#                             local_alt.add(pos0)
#                         elif _base_ne_ref(seq[qpos], reference[idx]) or (
#                             off == 0 and after_del
#                         ):
#                             local_alt.add(pos0)
                        
#                     qpos += 1
#                 ref_pos0 += length
#             elif op == _D:
#                 for off in range(length):
#                     pos0 = ref_pos0 + off
#                     idx = pos0 - ref_start
#                     if 0 <= idx < ref_len:
#                         local_alt.add(pos0)
#                 ref_pos0 += length
#             elif op == _I or op == _S:
#                 qpos += length
#             elif op == _N:
#                 ref_pos0 += length

#     return local_alt

# # ============================================================================
# # ── Pass 2: GL only at alt positions ─────────────────────────────────────────

# def _pass2_chunk(start: int, end: int) -> Tuple[Dict[int, List[float]], Set[int]]:
#     reads = _W_READS
#     reference = _W_REF
#     ref_start = _W_REF_START
#     ref_len = len(reference)
#     mbq = _W_MBQ
#     alt_pos = _W_ALT
#     alt_lo = _W_ALT_LO
#     alt_hi = _W_ALT_HI

#     local_acc: Dict[int, List[float]] = {}
#     local_real_alt: Set[int] = set()

#     qual_err = _QUAL_ERR_LOG10
#     qual_prob = _QUAL_PROB_LOG10
#     one_third = _LOG10_ONE_THIRD
#     ply = _LOG10_PLY
#     log10s = _log10_sum
#     del_qual = _REF_MODEL_DELETION_QUAL
#     # pre-bound del GL contribution (constant)
#     del_err_third = qual_err[del_qual] + one_third
#     del_prob = qual_prob[del_qual]

#     for read in reads[start:end]:
#         if read.is_unmapped or read.reference_start is None or read.query_sequence is None:
#             continue
#         cigar = read.cigartuples
#         if cigar is None:
#             continue
#         if read.is_secondary or read.is_supplementary:
#             continue
#         if read.is_duplicate or read.is_qcfail:
#             continue
#         if read.mapping_quality == 255:
#             continue

#         r_lo = int(read.reference_start)
#         r_hi = int(read.reference_end) if read.reference_end is not None else r_lo
#         if r_hi < alt_lo or r_lo > alt_hi:
#             continue

#         seq = read.query_sequence
#         quals = read.query_qualities
#         seq_len = len(seq)
#         qpos = 0
#         ref_pos0 = r_lo
#         n_ops = len(cigar)

#         for i, (op, length) in enumerate(cigar):
#             if op in _MATCH_OPS:
#                 before_ins = before_del = False
#                 after_del = False
#                 if i + 1 < n_ops:
#                     nxt = cigar[i + 1][0]
#                     if nxt == _I:
#                         before_ins = True
#                     elif nxt == _D:
#                         before_del = True
#                 if i - 1 >= 0:
#                     prev = cigar[i - 1][0]
#                     if prev == _D:
#                         after_del = True
#                 last = length - 1
#                 for off in range(length):
#                     if qpos >= seq_len:
#                         break
#                     pos0 = ref_pos0 + off
#                     if pos0 in alt_pos:
#                         idx = pos0 - ref_start
#                         if 0 <= idx < ref_len:
#                             qual = int(quals[qpos]) if quals is not None else 0
#                             if qual > mbq:
#                                 base = seq[qpos]
#                                 is_alt = _base_ne_ref(base, reference[idx])
#                                 if not is_alt and off == last and (before_ins or before_del):
#                                     is_alt = True
#                                 if not is_alt and off == 0 and after_del:
#                                     is_alt = True
#                                 q = qual if qual < 255 else 254
#                                 err_third = qual_err[q] + one_third
#                                 prob_log10 = qual_prob[q]
#                                 if is_alt:
#                                     ref_val, non_ref = err_third, prob_log10
#                                     local_real_alt.add(pos0)
#                                 else:
#                                     ref_val, non_ref = prob_log10, err_third
#                                 a = local_acc.get(pos0)
#                                 if a is None:
#                                     a = [0.0, 0.0, 0.0, 0]
#                                     local_acc[pos0] = a
#                                 a[0] += ref_val + ply
#                                 a[1] += log10s(ref_val, non_ref)
#                                 a[2] += non_ref + ply
#                                 a[3] += 1
#                     qpos += 1
#                 ref_pos0 += length

#             elif op == _D:
#                 for off in range(length):
#                     pos0 = ref_pos0 + off
#                     if pos0 in alt_pos:
#                         idx = pos0 - ref_start
#                         if 0 <= idx < ref_len:
#                             local_real_alt.add(pos0)
#                             a = local_acc.get(pos0)
#                             if a is None:
#                                 a = [0.0, 0.0, 0.0, 0]
#                                 local_acc[pos0] = a
#                             a[0] += del_err_third + ply
#                             a[1] += log10s(del_err_third, del_prob)
#                             a[2] += del_prob + ply
#                             a[3] += 1
#                 ref_pos0 += length

#             elif op == _I or op == _S:
#                 qpos += length
#             elif op == _N:
#                 ref_pos0 += length

#     return local_acc, local_real_alt

# ── Pass 1: collect alt positions (no quality filter) ────────────────────────

def _pass1_chunk(start: int, end: int) -> Set[int]:
    reads = _W_READS
    reference = _W_REF
    ref_start = _W_REF_START
    ref_len = len(reference)
    local_alt: Set[int] = set()

    for read in reads[start:end]:
        if read.is_unmapped or read.reference_start is None or read.query_sequence is None:
            continue
        cigar = read.cigartuples
        if cigar is None:
            continue
        if read.is_secondary or read.is_supplementary:
            continue
        if read.is_duplicate or read.is_qcfail:
            continue
        if read.mapping_quality == 255:
            continue

        seq = read.query_sequence
        seq_len = len(seq)
        qpos = 0
        ref_pos0 = int(read.reference_start)
        n_ops = len(cigar)

        for i, (op, length) in enumerate(cigar):
            if op in _MATCH_OPS:
                before_ins = before_del = False
                if i + 1 < n_ops:
                    nxt = cigar[i + 1][0]
                    if nxt == _I:
                        before_ins = True
                    elif nxt == _D:
                        before_del = True
                last = length - 1
                for off in range(length):
                    if qpos >= seq_len:
                        break
                    pos0 = ref_pos0 + off
                    idx = pos0 - ref_start
                    if 0 <= idx < ref_len:
                        if _base_ne_ref(seq[qpos], reference[idx]) or (
                            off == last and (before_ins or before_del)
                        ):
                            local_alt.add(pos0)
                    qpos += 1
                ref_pos0 += length
            elif op == _D:
                for off in range(length):
                    pos0 = ref_pos0 + off
                    idx = pos0 - ref_start
                    if 0 <= idx < ref_len:
                        local_alt.add(pos0)
                ref_pos0 += length
            elif op == _I or op == _S:
                qpos += length
            elif op == _N:
                ref_pos0 += length

    return local_alt

# ── Pass 2: GL only at alt positions ─────────────────────────────────────────

def _pass2_chunk(start: int, end: int) -> Tuple[Dict[int, List[float]], Set[int]]:
    reads = _W_READS
    reference = _W_REF
    ref_start = _W_REF_START
    ref_len = len(reference)
    mbq = _W_MBQ
    alt_pos = _W_ALT
    alt_lo = _W_ALT_LO
    alt_hi = _W_ALT_HI

    local_acc: Dict[int, List[float]] = {}
    local_real_alt: Set[int] = set()

    qual_err = _QUAL_ERR_LOG10
    qual_prob = _QUAL_PROB_LOG10
    one_third = _LOG10_ONE_THIRD
    ply = _LOG10_PLY
    log10s = _log10_sum
    del_qual = _REF_MODEL_DELETION_QUAL
    # pre-bound del GL contribution (constant)
    del_err_third = qual_err[del_qual] + one_third
    del_prob = qual_prob[del_qual]

    for read in reads[start:end]:
        if read.is_unmapped or read.reference_start is None or read.query_sequence is None:
            continue
        cigar = read.cigartuples
        if cigar is None:
            continue
        if read.is_secondary or read.is_supplementary:
            continue
        if read.is_duplicate or read.is_qcfail:
            continue
        if read.mapping_quality == 255:
            continue

        r_lo = int(read.reference_start)
        r_hi = int(read.reference_end) if read.reference_end is not None else r_lo
        if r_hi < alt_lo or r_lo > alt_hi:
            continue

        seq = read.query_sequence
        quals = read.query_qualities
        seq_len = len(seq)
        qpos = 0
        ref_pos0 = r_lo
        n_ops = len(cigar)

        for i, (op, length) in enumerate(cigar):
            if op in _MATCH_OPS:
                before_ins = before_del = False
                if i + 1 < n_ops:
                    nxt = cigar[i + 1][0]
                    if nxt == _I:
                        before_ins = True
                    elif nxt == _D:
                        before_del = True
                last = length - 1
                for off in range(length):
                    if qpos >= seq_len:
                        break
                    pos0 = ref_pos0 + off
                    if pos0 in alt_pos:
                        idx = pos0 - ref_start
                        if 0 <= idx < ref_len:
                            qual = int(quals[qpos]) if quals is not None else 0
                            if qual > mbq:
                                base = seq[qpos]
                                is_alt = _base_ne_ref(base, reference[idx])
                                if not is_alt and off == last and (before_ins or before_del):
                                    is_alt = True
                                q = qual if qual < 255 else 254
                                err_third = qual_err[q] + one_third
                                prob_log10 = qual_prob[q]
                                if is_alt:
                                    ref_val, non_ref = err_third, prob_log10
                                    local_real_alt.add(pos0)
                                else:
                                    ref_val, non_ref = prob_log10, err_third
                                a = local_acc.get(pos0)
                                if a is None:
                                    a = [0.0, 0.0, 0.0, 0]
                                    local_acc[pos0] = a
                                a[0] += ref_val + ply
                                a[1] += log10s(ref_val, non_ref)
                                a[2] += non_ref + ply
                                a[3] += 1
                    qpos += 1
                ref_pos0 += length

            elif op == _D:
                # for off in range(length):
                #     pos0 = ref_pos0 + off
                #     if pos0 in alt_pos:
                #         idx = pos0 - ref_start
                #         if 0 <= idx < ref_len:
                #             local_real_alt.add(pos0)
                #             a = local_acc.get(pos0)
                #             if a is None:
                #                 a = [0.0, 0.0, 0.0, 0]
                #                 local_acc[pos0] = a
                #             a[0] += del_err_third + ply
                #             a[1] += log10s(del_err_third, del_prob)
                #             a[2] += del_prob + ply
                #             a[3] += 1
                ref_pos0 += length

            elif op == _I or op == _S:
                qpos += length
            elif op == _N:
                ref_pos0 += length

    return local_acc, local_real_alt


# ── Vectorised passes ─────────────────────────────────────────────────────────
# Same two passes as _pass1_chunk / _pass2_chunk above (kept as the reference
# they are checked against), with the per-base Python loop replaced by numpy
# over a flat layout of every match block in the chunk. Flat order is read
# order, then block order, then offset: the order the loops above visit bases
# in, so every per-position sum adds the same terms in the same sequence.

_FLAG_SKIP = 0x4 | 0x100 | 0x200 | 0x400 | 0x800  # unmapped/secondary/qcfail/dup/supplementary


def _build_gl_tables():
    """Per-base addends of _pass2_chunk, indexed by 2 * quality + is_alt."""
    t0 = np.zeros(2 * 255, dtype=np.float64)
    t1 = np.zeros(2 * 255, dtype=np.float64)
    t2 = np.zeros(2 * 255, dtype=np.float64)
    for q in range(255):
        err_third = _QUAL_ERR_LOG10[q] + _LOG10_ONE_THIRD
        prob_log10 = _QUAL_PROB_LOG10[q]
        for is_alt in (0, 1):
            if is_alt:
                ref_val, non_ref = err_third, prob_log10
            else:
                ref_val, non_ref = prob_log10, err_third
            k = 2 * q + is_alt
            t0[k] = ref_val + _LOG10_PLY
            t1[k] = _log10_sum(ref_val, non_ref)
            t2[k] = non_ref + _LOG10_PLY
    return t0, t1, t2


_GL_T0, _GL_T1, _GL_T2 = _build_gl_tables()


def _chunk_layout(start: int, end: int, second_pass: bool):
    """
    Flat arrays for the match-block bases of reads[start:end].

    Returns ``(seq, qual, qidx, ridx, is_tail, del_idx)``: read bases and (pass
    2 only) qualities of the kept reads end to end; per in-reference match base
    its offset into those and into the reference string; whether it is the last
    base of a block followed by an insertion/deletion; and (pass 1 only) the
    in-reference reference offsets under deletions. None if nothing is left.
    """
    reads = _W_READS
    ref_start = _W_REF_START
    ref_len = len(_W_REF)
    if second_pass:
        alt_lo = _W_ALT_LO
        alt_hi = _W_ALT_HI

    seqs: List[str] = []
    quals: List[bytes] = []
    blk_q: List[int] = []
    blk_r: List[int] = []
    blk_n: List[int] = []
    blk_tail: List[bool] = []
    del_r: List[int] = []
    del_n: List[int] = []
    qbase = 0

    for read in reads[start:end]:
        if read.flag & _FLAG_SKIP or read.reference_start is None:
            continue
        seq = read.query_sequence
        if seq is None:
            continue
        cigar = read.cigartuples
        if cigar is None:
            continue
        if read.mapping_quality == 255:
            continue

        ref_pos0 = int(read.reference_start)
        if second_pass:
            r_hi = int(read.reference_end) if read.reference_end is not None else ref_pos0
            if r_hi < alt_lo or ref_pos0 > alt_hi:
                continue

        seq_len = len(seq)
        qpos = 0
        n_ops = len(cigar)
        for i, (op, length) in enumerate(cigar):
            if op in _MATCH_OPS:
                # The loops above stop a block early once the read runs out of bases.
                n = seq_len - qpos
                if n > length:
                    n = length
                if n > 0:
                    blk_q.append(qbase + qpos)
                    blk_r.append(ref_pos0 - ref_start)
                    blk_n.append(n)
                    blk_tail.append(
                        n == length and i + 1 < n_ops and cigar[i + 1][0] in (_I, _D)
                    )
                    qpos += n
                ref_pos0 += length
            elif op == _D:
                if not second_pass:
                    del_r.append(ref_pos0 - ref_start)
                    del_n.append(length)
                ref_pos0 += length
            elif op == _I or op == _S:
                qpos += length
            elif op == _N:
                ref_pos0 += length

        seqs.append(seq)
        if second_pass:
            q = read.query_qualities
            qb = bytes(seq_len) if q is None else q.tobytes()
            if len(qb) != seq_len:
                raise ValueError(
                    f"read {read.query_name}: {len(qb)} qualities for {seq_len} bases"
                )
            quals.append(qb)
        qbase += seq_len

    del_idx = None
    if del_r:
        dn = np.asarray(del_n, dtype=np.int64)
        d_first = np.cumsum(dn) - dn
        del_idx = np.repeat(np.asarray(del_r, dtype=np.int64), dn) + (
            np.arange(int(dn.sum()), dtype=np.int64) - np.repeat(d_first, dn)
        )
        del_idx = del_idx[(del_idx >= 0) & (del_idx < ref_len)]

    if not blk_n:
        return None, None, None, None, None, del_idx

    n_arr = np.asarray(blk_n, dtype=np.int64)
    total = int(n_arr.sum())
    first = np.cumsum(n_arr) - n_arr
    step = np.arange(total, dtype=np.int64) - np.repeat(first, n_arr)
    ridx = np.repeat(np.asarray(blk_r, dtype=np.int64), n_arr) + step
    qidx = np.repeat(np.asarray(blk_q, dtype=np.int64), n_arr) + step
    is_tail = np.zeros(total, dtype=bool)
    is_tail[(first + n_arr - 1)[np.asarray(blk_tail, dtype=bool)]] = True

    if total and (int(ridx.min()) < 0 or int(ridx.max()) >= ref_len):
        inside = (ridx >= 0) & (ridx < ref_len)
        ridx, qidx, is_tail = ridx[inside], qidx[inside], is_tail[inside]

    seq_arr = np.frombuffer("".join(seqs).encode("latin-1"), dtype=np.uint8)
    qual_arr = np.frombuffer(b"".join(quals), dtype=np.uint8) if second_pass else None
    return seq_arr, qual_arr, qidx, ridx, is_tail, del_idx


# Reads laid out at a time. A whole pool task (~40k reads, ~6M bases) needs
# ~50 MB per index array: every one is a fresh mapping the kernel has to fault
# in and zero, and a dozen workers doing that at once slow each other 4x
# (measured). A few hundred reads keep the arrays in cache and in reused heap.
_LAYOUT_READS = 512


def _chunk_layouts(start: int, end: int, second_pass: bool):
    """_chunk_layout of reads[start:end], a few hundred reads at a time, in order."""
    for lo in range(start, end, _LAYOUT_READS):
        yield _chunk_layout(lo, min(lo + _LAYOUT_READS, end), second_pass)


def _pass1_chunk_fast(start: int, end: int) -> np.ndarray:
    """_pass1_chunk as sorted unique offsets into the reference string."""
    parts = []
    for seq, _qual, qidx, ridx, is_tail, del_idx in _chunk_layouts(start, end, False):
        if seq is not None and len(ridx):
            # _base_ne_ref: equal, or equal once both are folded with | 0x20.
            is_alt = (seq[qidx] | 0x20) != _W_REF_FOLD[ridx]
            is_alt |= is_tail
            parts.append(ridx[is_alt])
        if del_idx is not None and len(del_idx):
            parts.append(del_idx)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def _pass2_chunk_fast(start: int, end: int):
    """
    _pass2_chunk as arrays: ``(idx, s0, s1, s2, count, real_alt_idx)``, with
    ``idx`` / ``real_alt_idx`` sorted unique offsets into the reference string.
    """
    empty = np.empty(0, dtype=np.int64)
    none = (empty, np.empty(0), np.empty(0), np.empty(0), empty, empty)

    # qual > mbq, for any integer mbq (qualities are 0..255).
    mbq = min(max(_W_MBQ, -1), 255)
    r_parts = []
    k_parts = []
    alt_parts = []
    for seq, qual, qidx, ridx, is_tail, _del in _chunk_layouts(start, end, True):
        if seq is None or not len(ridx):
            continue
        sel = np.flatnonzero(_W_ALT_MASK[ridx] & (qual[qidx].astype(np.int16) > mbq))
        if not len(sel):
            continue
        r_part = ridx[sel]
        qsel = qidx[sel]
        alt_part = (seq[qsel] | 0x20) != _W_REF_FOLD[r_part]
        alt_part |= is_tail[sel]
        r_parts.append(r_part)
        k_parts.append(np.minimum(qual[qsel], 254).astype(np.intp) * 2 + alt_part)
        alt_parts.append(alt_part)
    if not r_parts:
        return none
    # Joined back in read order, so the sums below add up exactly as before.
    r = np.concatenate(r_parts)
    k = np.concatenate(k_parts)
    is_alt = np.concatenate(alt_parts)

    lo = int(r.min())
    local = r - lo
    size = int(r.max()) - lo + 1
    # bincount adds the weights one by one in input order, i.e. each position
    # receives its addends in read order, exactly like ``a[0] += ...`` above.
    count = np.bincount(local, minlength=size)
    s0 = np.bincount(local, weights=_GL_T0[k], minlength=size)
    s1 = np.bincount(local, weights=_GL_T1[k], minlength=size)
    s2 = np.bincount(local, weights=_GL_T2[k], minlength=size)
    hit = np.flatnonzero(count)
    return hit + lo, s0[hit], s1[hit], s2[hit], count[hit], np.unique(r[is_alt])


def _run_pool(fn, ranges, n_workers: int):
    if n_workers == 1:
        return [fn(s, e) for s, e in ranges]
    ctx = mp.get_context("fork")
    # No cycle collection in the workers: a collection there walks the ~2M reads
    # inherited from the parent and, by writing to each object's header, makes
    # the kernel copy that whole heap into every worker. The tasks build no
    # reference cycles, and the workers exit with the pool.
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx, initializer=gc.disable
    ) as pool:
        futs = [pool.submit(fn, s, e) for s, e in ranges]
        return [f.result() for f in futs]


def get_candidated_positions(reads, reference_path, region, min_base_quality_score, heterozygosity):
    try:
        return _get_candidated_positions(
            reads, reference_path, region, min_base_quality_score, heterozygosity
        )
    finally:
        # The worker globals outlive the call; left set, they keep the whole
        # read list (~1.7 GB for 2M reads) alive after the caller drops it.
        global _W_READS, _W_REF, _W_REF_FOLD, _W_ALT_MASK
        _W_READS = _W_REF = _W_REF_FOLD = _W_ALT_MASK = None


def _get_candidated_positions(reads, reference_path, region, min_base_quality_score, heterozygosity):

    region_start = int(region['start'])-1
    region_end = int(region['end'])
    with pysam.FastaFile(str(reference_path)) as fasta:
        if region['chr'] not in fasta.references:
            raise KeyError(f"chromosome {region['chr']} not in reference: {list(fasta.references)}")
        reference = fasta.fetch(region['chr'], region_start, region_end)
    

    """
    Per-position isActive classification (alt evidence + non-ref posterior > 0).
    """
    n_reads = len(reads)

    global _W_READS, _W_REF, _W_REF_START, _W_MBQ, _W_ALT_LO, _W_ALT_HI
    global _W_REF_FOLD, _W_ALT_MASK
    _W_READS = reads
    _W_REF = reference
    _W_REF_START = region_start
    _W_MBQ = int(min_base_quality_score)

    max_workers_env = os.environ.get("OURS_PROB_WORKERS")
    if max_workers_env:
        try:
            n_workers = max(1, int(max_workers_env))
        except ValueError:
            n_workers = max(1, min(os.cpu_count() or 4, 16))
    else:
        n_workers = max(1, min(os.cpu_count() or 4, 16))
    n_workers = min(n_workers, max(1, os.cpu_count() or 1))
    chunk_size = max(5_000, n_reads // (n_workers * 4) or 5_000)
    ranges = [(s, min(s + chunk_size, n_reads)) for s in range(0, n_reads, chunk_size)]
    # Short lists: stay single-process (avoids fork overhead)
    if n_reads < 20_000:
        n_workers = 1

    # Everything below works on offsets into `reference` (pos0 - region_start).
    ref_len = len(reference)
    _W_REF_FOLD = np.frombuffer(reference.encode("latin-1"), dtype=np.uint8) | 0x20

    alt_mask = np.zeros(ref_len, dtype=bool)
    for partial in _run_pool(_pass1_chunk_fast, ranges, n_workers):
        alt_mask[partial] = True

    alt_idx = np.flatnonzero(alt_mask)
    if not len(alt_idx):
        return {"active_positions": set(), "no_active_positions": set()}

    _W_ALT_MASK = alt_mask
    _W_ALT_LO = region_start + int(alt_idx[0])
    _W_ALT_HI = region_start + int(alt_idx[-1])

    # Chunks are merged in order, as the dict merge did: the first chunk to
    # reach a position sets its sums, later ones add to them.
    acc0 = np.zeros(ref_len, dtype=np.float64)
    acc1 = np.zeros(ref_len, dtype=np.float64)
    acc2 = np.zeros(ref_len, dtype=np.float64)
    acc_n = np.zeros(ref_len, dtype=np.int64)
    real_alt_mask = np.zeros(ref_len, dtype=bool)
    for idx, s0, s1, s2, count, real_alt in _run_pool(_pass2_chunk_fast, ranges, n_workers):
        acc0[idx] += s0
        acc1[idx] += s1
        acc2[idx] += s2
        acc_n[idx] += count
        real_alt_mask[real_alt] = True

    # Only positions with alt evidence can be returned, so the posterior (same
    # scalar code as _get_prob_fast, on Python floats) is evaluated for those.
    ply = _LOG10_PLY
    c0, c1, c2 = _make_posterior_consts(float(heterozygosity))
    real_idx = np.flatnonzero(real_alt_mask)
    act_pos_set = set()
    for i, rc, a0, a1, a2 in zip(
        real_idx.tolist(),
        acc_n[real_idx].tolist(),
        acc0[real_idx].tolist(),
        acc1[real_idx].tolist(),
        acc2[real_idx].tolist(),
    ):
        if rc <= 0:
            continue
        denom = rc * ply
        if _nonref_posterior_ploidy2_fast(a0 - denom, a1 - denom, a2 - denom, c0, c1, c2) > 0.0:
            act_pos_set.add(region_start + i)

    # bef = -1
    # cand_set = set()
    # for pos in act_pos_set:
    #     if pos == bef + 1:
    #         continue
    #     else :
    #         bef = pos
    #         cand_set.add(pos)

    return act_pos_set

# ============================================================================
# ── Get quality of active probability ─────────────────────────────────────────

def get_quality_of_act_prob(active_probs, candidated_positions, act_prob):
    cand_cnt = 0
    for pos, prob in active_probs:
        if prob < act_prob:
            continue
        if pos in candidated_positions:
            cand_cnt += 1
    return cand_cnt / len(candidated_positions)

def index_active_probs(active_probs, candidated_positions):
    """
    ``active_probs`` (``[(pos, prob), ...]``) as arrays for the threshold search.

    Returns ``(positions, probabilities, is_candidate)``. The search asks the
    same two questions of the same 1.7M loci at 20 thresholds; with the columns
    and the ``pos in candidated_positions`` lookups done once, each question is
    a single array pass (``get_region_cnt_indexed`` /
    ``get_quality_of_act_prob_indexed``) instead of a Python loop.
    """
    n = len(active_probs)
    positions = np.fromiter((pos for pos, _ in active_probs), dtype=np.int64, count=n)
    probabilities = np.fromiter((prob for _, prob in active_probs), dtype=np.float64, count=n)
    is_candidate = np.fromiter(
        (pos in candidated_positions for pos, _ in active_probs), dtype=bool, count=n
    )
    return positions, probabilities, is_candidate


def get_region_cnt_indexed(index, threshold):
    """get_region_cnt(active_probs, threshold) on index_active_probs() arrays."""
    positions, probabilities, _ = index
    # `if prob < threshold: continue`, kept in that form so a NaN stays in.
    kept = positions[~(probabilities < threshold)]
    if not kept.size:
        return 0
    previous = np.empty_like(kept)
    previous[0] = -1
    previous[1:] = kept[:-1]
    return int(np.count_nonzero(kept != previous + 1))


def get_quality_of_act_prob_indexed(index, n_candidated_positions, act_prob):
    """get_quality_of_act_prob(...) on index_active_probs() arrays."""
    _, probabilities, is_candidate = index
    cand_cnt = int(np.count_nonzero(is_candidate & ~(probabilities < act_prob)))
    return cand_cnt / n_candidated_positions


def rebuild_candidated_positions(candidated_positions, active_probability_threshold, active_probs):
    new_candidated_positions = set()
    for pos, prob in active_probs:
        if prob < active_probability_threshold:
            continue
        if pos in candidated_positions:
            new_candidated_positions.add(pos)
    return new_candidated_positions

def calculate_quality_of_events(
    *,
    region: AssemblyRegionResult,
    n_haplotypes: int,
    hap_events: Dict[int, Dict[int, Event]],
    log10_lik: Sequence[Sequence[float]],
    contamination: float,
    max_alternate_alleles: int,
    snp_heterozygosity: float,
    indel_heterozygosity: float,
    read_starts: Optional[Sequence[int]] = None,
    read_ends: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Per-allele QUAL for events in one assembly region (HC AFC path).

    Mirrors ``_genotype_region_python`` through allele QUAL / site QUAL, but
    returns ``{"event": Event, "quality": allele_qual, "site_quality": site_qual}``
    for each alt that passes ``stand_call_conf`` (spanning ``*`` skipped).
    """
    log10_call_err = 0.000
    sample_ploidy = 2
    # Prefer PairHMM matrix width when rows exist (column-aligned haplotypes).
    n_hap = int(n_haplotypes)
    if log10_lik and log10_lik[0]:
        n_hap = len(log10_lik[0])
    hap_maps: Dict[int, Dict[int, Event]] = {
        hi: (hap_events.get(hi) or {}) for hi in range(n_hap)
    }
    loci: Dict[SiteKey, str] = {}
    for emap in hap_maps.values():
        for ev in emap.values():
            loci[(ev.contig, ev.start)] = ev.contig
    if not loci:
        return []

    output_quality: List[Dict[str, Any]] = []
    active_start = int(region.active_start)
    active_end = int(region.active_end)
    c = min(max(float(contamination), 0.0), 0.5)
    ref_pc, snp_pc, indel_pc = _afc_pseudocounts(
        float(snp_heterozygosity), float(indel_heterozygosity)
    )

    n_reads = len(log10_lik)
    starts = list(read_starts) if read_starts is not None else []
    ends = list(read_ends) if read_ends is not None else []
    have_spans = len(starts) == n_reads and len(ends) == n_reads and n_reads > 0

    for chrom, pos in sorted(loci.keys(), key=lambda x: (x[0], x[1])):
        if chrom != region.chrom or pos < active_start or pos > active_end:
            continue

        starting: List[Event] = []
        allele_hap_map: Dict[str, List[int]] = defaultdict(list)
        ref_haps: List[int] = []
        for hi, emap in hap_maps.items():
            overlapping = get_overlapping_events(emap, pos)
            if not overlapping:
                ref_haps.append(hi)
                continue
            starts_here = [e for e in overlapping if e.start == pos]
            if starts_here:
                starting.extend(starts_here)
            else:
                allele_hap_map[SPAN_DEL].append(hi)

        if not starting and SPAN_DEL not in allele_hap_map:
            continue

        ref_a, merged_alts = _merge_alleles_at_locus(starting) if starting else ("", [])
        for hi, emap in hap_maps.items():
            overlapping = get_overlapping_events(emap, pos)
            starts_here = [e for e in overlapping if e.start == pos]
            if not starts_here:
                continue
            for e in starts_here:
                if not ref_a:
                    continue
                if len(e.ref) == len(ref_a):
                    alt = e.alt
                elif len(e.ref) < len(ref_a) and ref_a.startswith(e.ref):
                    alt = e.alt + ref_a[len(e.ref) :]
                else:
                    alt = e.alt
                if alt != ref_a:
                    allele_hap_map[alt].append(hi)

        local_alts = [a for a in merged_alts if a in allele_hap_map]
        for a in list(allele_hap_map.keys()):
            if a != SPAN_DEL and a not in local_alts and a != ref_a:
                local_alts.append(a)
        has_span = bool(allele_hap_map.get(SPAN_DEL))
        # if not local_alts and not has_span:
        #     continue
        if not local_alts:
            continue  # only * (important)
        if not ref_a and local_alts:
            continue  # only * (important)

        var_end = int(pos) + len(ref_a) - 1
        # ov_start = int(pos) - _INFORMATIVE_READ_OVERLAP_MARGIN
        # ov_end = var_end + _INFORMATIVE_READ_OVERLAP_MARGIN
        ov_start = int(pos)
        ov_end = var_end
        if have_spans:
            site_rows = [
                log10_lik[i]
                for i in range(n_reads)
                if starts[i] <= ov_end and ends[i] >= ov_start
            ]
        else:
            site_rows = list(log10_lik)
        if not site_rows:
            continue

        alt_scores: List[Tuple[float, str, List[int]]] = []
        for alt_a in local_alts:
            uniq = sorted(set(allele_hap_map.get(alt_a, [])))
            if not uniq:
                continue
            score = sum(_log10sumexp([row[h] for h in uniq]) for row in site_rows)
            alt_scores.append((score, alt_a, uniq))
        alt_scores.sort(reverse=True)
        pre_cap = int(max_alternate_alleles) * 2
        pre = alt_scores[:pre_cap]
        if has_span:
            span_hs = sorted(set(allele_hap_map[SPAN_DEL]))
            if span_hs and all(a != SPAN_DEL for _, a, _ in pre):
                if len(pre) >= pre_cap:
                    pre = pre[: max(0, pre_cap - 1)]
                pre.append((0.0, SPAN_DEL, span_hs))
        if not pre:
            continue      # only * (important)

        alts = [a for _, a, _ in pre]
        allele_hap_lists: List[List[int]] = [list(ref_haps)] + [
            sorted(set(hs)) for _, _, hs in pre
        ]
        n_allele = len(allele_hap_lists)

        read_allele_ll: List[List[float]] = []
        for row in site_rows:
            read_allele_ll.append(
                [
                    _log10sumexp([row[h] for h in hap_list]) if hap_list else -1.0e300
                    for hap_list in allele_hap_lists
                ]
            )

        if c > 0.0:
            read_allele_ll = _apply_contamination_downsampling(read_allele_ll, c)
            if not read_allele_ll:
                continue      # only * (important)

        gls = _diploid_gls_from_read_allele_ll(read_allele_ll, n_allele)

        keep = _most_likely_alt_indices(gls, n_allele, int(max_alternate_alleles))
        if len(keep) != n_allele:
            gls, _, keep = _subset_diploid_gls(gls, n_allele, keep)
            alts = [alts[i - 1] for i in keep[1:]]
            read_allele_ll = [[row[i] for i in keep] for row in read_allele_ll]
            n_allele = len(keep)

        span_del_index: Optional[int] = None
        for ai, alt in enumerate(alts):
            if alt == SPAN_DEL:
                span_del_index = ai + 1
                break

        allele_lengths = [len(ref_a)] + [
            0 if a == SPAN_DEL else len(a) for a in alts
        ]
        log10_p_ref, log10_absent, _mle = _allele_frequency_calculator_diploid(
            gls,
            allele_lengths,
            ref_pc,
            snp_pc,
            indel_pc,
            span_del_index=span_del_index,
        )

        kept_alt_local: List[int] = []
        for a in range(1, n_allele):
            if log10_absent[a] + 1e-10 < log10_call_err:
                kept_alt_local.append(a)
        if span_del_index is not None and kept_alt_local == [span_del_index]:
            continue      # only * (important)
        if not kept_alt_local:
            continue      # no kept alt (important)

        site_qual = 0.0 if log10_p_ref >= 0.0 else min(10000.0, -10.0 * log10_p_ref)

        for a in kept_alt_local:
            alt = alts[a - 1]
            if alt == SPAN_DEL:
                continue
            allele_qual = (
                0.0
                if log10_absent[a] >= 0.0
                else min(10000.0, -10.0 * log10_absent[a])
            )
            output_quality.append(
                {
                    "event": Event(chrom, int(pos), ref_a, alt),
                    "quality": float(allele_qual),
                    "site_quality": float(site_qual),
                }
            )

    return output_quality



def events_filtering_in_region(
    *,
    region: AssemblyRegionResult,
    n_haplotypes: int,
    hap_events: Dict[int, Dict[int, Event]],
) -> List[Event]:
    # Collect event-start loci and per-haplotype EventMaps.
    hap_maps: Dict[int, Dict[int, Event]] = {
        hi: (hap_events.get(hi) or {}) for hi in range(n_haplotypes)
    }
    loci: List[Event] = []
    results: List[Event] = []
    for emap in hap_maps.values():
        for ev in emap.values():
            loci.append(ev)

    if not loci:
        return []

    active_start = int(region.active_start)
    active_end = int(region.active_end)

    # Whether a locus keeps its events depends only on the position and the
    # haplotype EventMaps, not on which haplotype's event is being visited. The
    # same position comes up once per haplotype carrying an event there, so
    # decide once per position and reuse the answer.
    keep_by_pos: Dict[int, bool] = {}
    for ev in sorted(loci, key=lambda x: x.start):
        pos = ev.start
        if ev.contig != region.chrom or pos < active_start or pos > active_end:
            continue
        keep = keep_by_pos.get(pos)
        if keep is None:
            keep = keep_by_pos[pos] = _locus_has_local_alt(hap_maps, pos)
        if keep:
            results.append(ev)

    return results


def _locus_has_local_alt(hap_maps: Dict[int, Dict[int, Event]], pos: int) -> bool:
    """True if some haplotype carries a non-ref allele that starts at ``pos``."""
    # Events that START at this locus (candidate alts), plus spanning-del support.
    starting: List[Event] = []
    allele_hap_map: Dict[str, List[int]] = defaultdict(list)  # alt or SPAN_DEL -> haps
    ref_haps: List[int] = []
    # (hap index, its events starting here), in haplotype order, for the
    # allele-assignment pass below.
    haps_starting_here: List[Tuple[int, List[Event]]] = []
    for hi, emap in hap_maps.items():
        overlapping = get_overlapping_events(emap, pos)
        if not overlapping:
            ref_haps.append(hi)
            continue
        starts_here = [e for e in overlapping if e.start == pos]
        if starts_here:
            starting.extend(starts_here)
            # Hap will be assigned after allele merge/padding.
            haps_starting_here.append((hi, starts_here))
        else:
            # Event starts upstream and covers loc → spanning deletion.
            allele_hap_map[SPAN_DEL].append(hi)

    if not starting and SPAN_DEL not in allele_hap_map:
        return False

    ref_a, merged_alts = _merge_alleles_at_locus(starting) if starting else ("", [])
    # Assign haplotypes whose events start here to the padded alt alleles.
    for hi, starts_here in haps_starting_here:
        for e in starts_here:
            if not ref_a:
                continue
            if len(e.ref) == len(ref_a):
                alt = e.alt
            elif len(e.ref) < len(ref_a) and ref_a.startswith(e.ref):
                alt = e.alt + ref_a[len(e.ref) :]
            else:
                alt = e.alt
            if alt != ref_a:
                allele_hap_map[alt].append(hi)

    # If locus only has spanning dels (no local alt), skip — HC does not emit lone *.
    local_alts = [a for a in merged_alts if a in allele_hap_map]
    # Also keep any alt that was mapped even if merge missed it.
    for a in list(allele_hap_map.keys()):
        if a != SPAN_DEL and a not in local_alts and a != ref_a:
            local_alts.append(a)
    has_span = bool(allele_hap_map.get(SPAN_DEL))
    if not local_alts and not has_span:
        return False
    if not local_alts and has_span:
        return False  # only *
    if not ref_a and local_alts:
        # Should not happen if starting events exist; defensive.
        return False

    return True


def get_quality_score_of_removed_events(
    events_quality: Sequence[Dict[str, Any]],
    removed_events: Sequence[Event],
) -> List[float]:
    """
    QUAL scores for removed EventMap alleles, joined from ``events_quality``.

    Join is from each removed event → scored allele (not the reverse), because
    QUAL alleles may be merged/padded relative to EventMap REF/ALT. Matching
    prefers exact ``(contig, POS, REF, ALT)``, then same-locus padded QUAL
    alleles whose REF/ALT startswith the removed allele.

    Returns one QUAL float per removed event that found a match, sorted
    ascending. Removed alleles with no scored QUAL are omitted.
    """
    def _allele_key(ev: Event) -> Tuple[str, int, str, str]:
        return (
            str(ev.contig),
            int(ev.start),
            str(ev.ref).upper(),
            str(ev.alt).upper(),
        )

    qual_by_key: Dict[Tuple[str, int, str, str], float] = {}
    qual_by_locus: Dict[Tuple[str, int], List[Tuple[str, str, float]]] = {}
    for obj in events_quality:
        ev = obj["event"]
        key = _allele_key(ev)
        q = float(obj["quality"])
        prev = qual_by_key.get(key)
        if prev is None or q > prev:
            qual_by_key[key] = q
        qual_by_locus.setdefault((key[0], key[1]), []).append((key[2], key[3], q))

    scores: List[float] = []
    for ev in removed_events:
        rk = _allele_key(ev)
        q = qual_by_key.get(rk)
        if q is None:
            best_q: Optional[float] = None
            for ref_q, alt_q, qq in qual_by_locus.get((rk[0], rk[1]), ()):
                if ref_q.startswith(rk[2]) and alt_q.startswith(rk[3]):
                    if best_q is None or qq > best_q:
                        best_q = qq
            q = best_q
        if q is not None:
            scores.append(float(q))

    scores.sort()
    return scores


_CP_BOUNDS = {
    "gcp": (1.0, 30.0),
    "gmr": (10.0, 60.0),
    "indel_heter": (0.00001, 0.001),
    "cff": (0.0, 0.5),
    "aa": (1, 20),
    "bqs": (10, 50),
    "scc": (0.0, 100.0),
}

# Exploration order: ``scc`` first because it gates emission directly and is
# the strongest FP control available, then the PairHMM-shaping knobs, which move
# the likelihood matrix (and therefore every call) the most per unit of change,
# then the genotyping knobs, which are fine adjustments by comparison.
_CP_ORDER: Tuple[str, ...] = ("scc", "gmr", "bqs", "gcp", "indel_heter", "aa", "cff")

# Default search set: the knobs measured to actually move ADV2. On the recorded
# run, scc 42→48, bqs 27→30, gcp 7→5 and gmr 30→35 each changed the score, while
# indel_heter 0.0002→0.00025, aa 4→3 and cff 0.0→0.02 all reproduced ADV2
# 85.666024 with byte-identical TP/FP/FN. cff in particular cannot matter at
# small steps: contamination downsampling drops ``int(total * cff)`` reads, which
# is 0 for any site with fewer than 1/cff informative reads. Excluded knobs stay
# fully supported and can be re-enabled per call via ``knobs=``.
_CP_DEFAULT_KNOBS: Tuple[str, ...] = ("scc", "gmr", "bqs", "gcp")

# ``indel_heter`` steps multiplicatively (it spans two orders of magnitude);
# every other knob steps additively. Steps are deliberately small so a single
# cycle never jumps across the useful part of the range.
_CP_MULTIPLICATIVE = frozenset({"indel_heter"})
_CP_STEPS: Dict[str, float] = {
    # scc=48 beat both 42 and 54 on the recorded run, so the optimum is inside
    # a 12-wide window: step at 4 and refine to 1 to resolve it.
    "scc": 4.0,
    "gmr": 5.0,
    "bqs": 3.0,
    "gcp": 2.0,
    "indel_heter": 1.25,
    "aa": 1.0,
    "cff": 0.02,
}
_CP_MIN_STEPS: Dict[str, float] = {
    "scc": 1.0,
    "gmr": 2.0,
    "bqs": 1.0,
    "gcp": 1.0,
    "indel_heter": 1.10,
    "aa": 1.0,
    "cff": 0.01,
}

# First direction probed per knob, taken from recorded runs rather than from
# assumptions about which way a knob "should" go:
#   gmr 30→20 together with cff 0.0→0.15 landed on ADV2 83.05, while the
#   gmr=45 / cff=0.05 / gcp=1 configuration recorded ADV2 86.06 — so gmr is
#   probed upward, cff downward, gcp downward.
#   indel_heter 0.00025 is recorded at ADV2 86.28 vs 86.06 at 0.0002, so it is
#   probed upward.
#   scc=0.0 emitted FP 1307 at ADV2 83.05 while scc=42.0 emitted FP 966 at
#   ADV2 86.06, so it is probed upward.
# Both directions are still reachable: a rejected probe brackets by queueing the
# opposite sign, so no direction is permanently assumed.
_CP_FIRST_SIGN: Dict[str, int] = {
    "scc": +1,
    "gmr": +1,
    "bqs": +1,
    "gcp": -1,
    "indel_heter": +1,
    "aa": -1,
    "cff": -1,
}


def control_parameters(
    gcp: float,
    gmr: float,
    indel_heter: float,
    cff: float,
    aa: int,
    heter: float,
    bqs: int,
    scc: float = 0.0,
    adv2: Optional[float] = None,
    removed_events_quality: Optional[Sequence[float]] = None,
    n_removed_events: Optional[int] = None,
    top_cnt: Optional[int] = None,
    high_qual_threshold: float = 100.0,
    cycle: Optional[int] = None,
    knobs: Optional[Sequence[str]] = None,
) -> Tuple[float, float, float, float, int, int, float]:
    """
    Propose the next parameter set to try, maximizing the ADV2 score.

    gcp -> a float value in [1.0, 30.0]
    gmr -> a float value in [10.0, 60.0]
    indel_heter -> a float value in [0.00001, 0.001]
    cff -> a float value in [0.0, 0.5]
    aa -> a integer value in [1, 20]
    bqs -> a integer value in [10, 50]
    scc -> a float value in [0.0, 100.0]

    ``scc`` is ``standard_min_confidence_threshold_for_calling``. It is searched
    like any other knob rather than derived from a heuristic, because it gates
    emission directly: it is the one parameter that drops low-confidence sites
    without perturbing the likelihood model underneath.

    ``heter`` is read for context but held fixed (not returned).

    Search is a bracketing coordinate ascent anchored on the best-scoring set
    seen so far. Each call evaluates the previous candidate: an improvement is
    accepted (its direction is remembered and re-queued for momentum), and a
    regression is rejected, which immediately queues the *opposite* direction
    for that knob so no knob is left stuck on one sign. Candidates are proposed
    from the best anchor only, every proposal is recorded so a configuration is
    never evaluated twice, and when all directions are exhausted the step sizes
    halve for a refinement pass.

    Only the knobs in ``knobs`` are searched (default ``_CP_DEFAULT_KNOBS``); the
    rest are returned exactly as passed in. A cycle costs several minutes, so a
    knob that cannot change the emitted VCF is pure waste: any probe that comes
    back with an objective identical to its anchor marks that knob inert and
    retires it for the remainder of the search.

    ``adv2`` is the objective. If it is unavailable (scoring failed), the call
    falls back to ``-top_cnt`` so the search still progresses, but that proxy is
    gameable: globally deflating QUAL lowers ``top_cnt`` while adding FPs, so
    prefer passing ``adv2``. Pass ``cycle=1`` on the first call to reset state.
    """
    def _clip(name: str, value: float) -> float:
        lo, hi = _CP_BOUNDS[name]
        return max(float(lo), min(float(hi), float(value)))

    def _as_out(
        p: Dict[str, float]
    ) -> Tuple[float, float, float, float, int, int, float]:
        return (
            _clip("gcp", p["gcp"]),
            _clip("gmr", p["gmr"]),
            _clip("indel_heter", p["indel_heter"]),
            _clip("cff", p["cff"]),
            int(round(_clip("aa", p["aa"]))),
            int(round(_clip("bqs", p["bqs"]))),
            _clip("scc", p["scc"]),
        )

    def _key(
        p: Dict[str, float]
    ) -> Tuple[float, float, float, float, int, int, float]:
        out = _as_out(p)
        return (
            round(out[0], 3),
            round(out[1], 3),
            round(out[2], 8),
            round(out[3], 4),
            out[4],
            out[5],
            round(out[6], 3),
        )

    current: Dict[str, float] = {
        "gcp": float(gcp),
        "gmr": float(gmr),
        "indel_heter": float(indel_heter),
        "cff": float(cff),
        "aa": float(aa),
        "bqs": float(bqs),
        "scc": float(scc),
    }

    # ADV2 is the objective; -top_cnt is only a fallback when scoring failed.
    if adv2 is not None:
        objective: Optional[float] = float(adv2)
    else:
        if top_cnt is None and removed_events_quality is not None:
            top_cnt = sum(
                1
                for q in removed_events_quality
                if float(q) > float(high_qual_threshold)
            )
        objective = None if top_cnt is None else -float(top_cnt)

    requested = tuple(knobs) if knobs is not None else _CP_DEFAULT_KNOBS
    unknown = [k for k in requested if k not in _CP_BOUNDS]
    if unknown:
        raise ValueError(f"unknown knob(s): {unknown}")
    # Canonical order, so the caller may pass the set in any order.
    active: Tuple[str, ...] = tuple(k for k in _CP_ORDER if k in set(requested))
    if not active:
        raise ValueError("at least one searchable knob is required")

    state = getattr(control_parameters, "_state", None)
    if state is None or (cycle is not None and int(cycle) <= 1):
        state = {
            "best": dict(current),
            "best_obj": None,
            "visited": {_key(current)},
            "queue": [(k, _CP_FIRST_SIGN[k]) for k in active],
            "pending": None,
            "tried": {k: set() for k in active},
            "steps": dict(_CP_STEPS),
            "refine_pass": 0,
            "active": active,
            "inert": set(),
            "moved": set(),
            "anchor_obj": None,
        }
    active = tuple(state["active"])

    # ── score the candidate that was just evaluated ──
    pending = state["pending"]
    if objective is not None:
        best_obj = state["best_obj"]
        if best_obj is None:
            state["best_obj"] = objective
            state["best"] = dict(current)
        elif pending is not None:
            knob, sign = pending
            anchor_obj = state["anchor_obj"]
            if anchor_obj is not None and abs(objective - float(anchor_obj)) >= 1e-9:
                state["moved"].add(knob)
            if objective > best_obj + 1e-9:
                state["best_obj"] = objective
                state["best"] = dict(current)
                # Direction paid off: let it run again after the other knobs.
                state["queue"].append((knob, sign))
            elif (
                anchor_obj is not None
                and abs(objective - float(anchor_obj)) < 1e-9
                and knob not in state["moved"]
            ):
                # Moving this knob reproduced the anchor's score exactly and it
                # has never changed the score, so it does not reach the emitted
                # VCF at this resolution. Retire it rather than spend another
                # multi-minute cycle on its mirror direction. A knob that has
                # already moved the score is exempt: there a tie just means the
                # two probes straddle its optimum.
                state["inert"].add(knob)
                state["tried"][knob].update((sign, -sign))
                state["queue"] = [q for q in state["queue"] if q[0] != knob]
            else:
                state["tried"][knob].add(sign)
                if -sign not in state["tried"][knob]:
                    # Bracket, but behind the other knobs: with several knobs and
                    # a <10 cycle budget, bracketing depth-first here would spend
                    # every cycle on the first knobs and never reach the rest.
                    state["queue"].append((knob, -sign))
    state["pending"] = None

    def _next_candidate():
        while state["queue"]:
            knob, sign = state["queue"].pop(0)
            if knob in state["inert"] or sign in state["tried"][knob]:
                continue
            cand = dict(state["best"])
            before = float(cand[knob])
            step = float(state["steps"][knob])
            if knob in _CP_MULTIPLICATIVE:
                cand[knob] = _clip(knob, before * (step if sign > 0 else 1.0 / step))
            else:
                cand[knob] = _clip(knob, before + sign * step)
            if abs(float(cand[knob]) - before) < 1e-12:
                # Already at a bound in this direction, so this probe teaches
                # nothing; bracket to the other side instead of dropping the
                # knob (e.g. cff=0.0 cannot decrease, but it can still rise).
                state["tried"][knob].add(sign)
                if -sign not in state["tried"][knob]:
                    state["queue"].insert(0, (knob, -sign))
                continue
            if _key(cand) in state["visited"]:
                continue
            return knob, sign, cand
        return None

    nxt = _next_candidate()
    while nxt is None and int(state["refine_pass"]) < 2:
        # Everything bracketed at this resolution: halve the steps and retry,
        # starting from the directions that actually paid off.
        state["refine_pass"] = int(state["refine_pass"]) + 1
        live = [k for k in active if k not in state["inert"]]
        if not live:
            break
        for knob in live:
            step = float(state["steps"][knob])
            floor = float(_CP_MIN_STEPS[knob])
            if knob in _CP_MULTIPLICATIVE:
                state["steps"][knob] = max(floor, 1.0 + (step - 1.0) / 2.0)
            else:
                state["steps"][knob] = max(floor, step / 2.0)
        state["tried"] = {k: set() for k in active}
        state["queue"] = [(k, _CP_FIRST_SIGN[k]) for k in live]
        nxt = _next_candidate()

    if nxt is None:
        # Search exhausted: hand back the best-known set unchanged.
        control_parameters._state = state
        return _as_out(state["best"])

    knob, sign, cand = nxt
    state["pending"] = (knob, sign)
    # Score of the anchor this candidate was derived from, so the next call can
    # tell "no effect" apart from "real regression".
    state["anchor_obj"] = state["best_obj"]
    state["visited"].add(_key(cand))
    control_parameters._state = state
    return _as_out(cand)

def get_stand_call_conf(events_quality: Sequence[Dict[str, Any]], n_events: int) -> float:
    """
    Return the smallest threshold.
    And then, the threshold have to satisfy following condition:
        when 'cnt' is sum(1 for q in events_quality if float(q) > threshold), the threshold should be mininum float that 'cnt' < n_events.
    """
    threshold_start = 0.0
    threshold_end = 100.0

    sorted_events_quality = sorted(events_quality, key=lambda x: float(x["quality"]), reverse=True)
    qualities = [float(x["quality"]) for x in sorted_events_quality]

    def _count_above(threshold: float) -> int:
        cnt = 0
        for q in qualities:
            if q > threshold:
                cnt += 1
            else:
                break
        return cnt

    if _count_above(threshold_start) < n_events:
        return threshold_start
    if _count_above(threshold_end) >= n_events:
        return threshold_end

    # Minimum threshold in [0, 100] with count(quality > T) < n_events.
    for _ in range(60):
        mid = (threshold_start + threshold_end) / 2.0
        if _count_above(mid) < n_events:
            threshold_end = mid
        else:
            threshold_start = mid

    return threshold_end

def get_count_of_events(
        haplotype_events_per_region: Sequence[Mapping[int, Mapping[int, Event]]],
    ) -> Tuple[Set[Tuple[str, int, str, str]], Set[int], int, int]:
        """
        Flatten EventMaps → unique allele keys + 1-based starts.

        Returns (allele_keys, start_positions_1based, n_event_instances, n_haps_with_events).
        """
        keys: Set[Tuple[str, int, str, str]] = set()
        starts: Set[int] = set()
        n_instances = 0
        n_haps = 0
        for region_maps in haplotype_events_per_region:
            for _hi, emap in region_maps.items():
                if not emap:
                    continue
                n_haps += 1
                for _start, event in emap.items():
                    n_instances += 1
                    key = (
                        str(event.contig),
                        int(event.start),
                        str(event.ref).upper(),
                        str(event.alt).upper(),
                    )
                    keys.add(key)
                    starts.add(int(event.start))
        return len(keys)
