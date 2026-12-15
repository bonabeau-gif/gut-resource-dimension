"""Gate 0.5 / figure 4: encoded bytes versus frozen-rule ecological sufficiency.

Each row is a complete, decodable lossy encoding of the consumption matrix. The
decoded matrix is scored by the authoritative upstream refit and the frozen rule
(G >= 0.95, Pearson drop <= 0.03, numerical convergence). Byte counts are payload
bytes for the stated arrays, with decoder assumptions recorded per row.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim
from paths import RAW, AUDIT

NCELL = 6174
MASK_BITS = 13                 # ceil(log2(6174)) for an explicit index list


def mask_bytes(n_links, full_mask=True):
    """Cheaper of a 6174-bit dense mask and an explicit 13-bit-per-link index list."""
    dense = math.ceil(NCELL / 8)
    sparse = math.ceil(n_links * MASK_BITS / 8)
    return (min(dense, sparse) if not full_mask else dense), dense, sparse


def quantize_log(vals, bits):
    lo, hi = np.log10(vals.min()), np.log10(vals.max())
    levels = max(1, (1 << bits) - 1)
    q = np.rint((np.log10(vals) - lo) / (hi - lo) * levels)
    deq = 10.0 ** (lo + q / levels * (hi - lo))
    return deq, float(np.max(np.abs(deq - vals) / vals)), 16   # +16 B for the two endpoints


def build(C):
    """Yield (name, decoded_matrix, payload_bytes, loss_note, decoder_note, extra)."""
    m = C > 0
    pos = C[m]
    n = int(m.sum())
    dense_mask = math.ceil(NCELL / 8)
    rows, cols = np.nonzero(m)

    # exact support, float64 strengths: lossless reference encoding
    yield ('exact_mask_float64_strengths', C.copy(), dense_mask + n * 8,
           'lossless', 'unpack 6174-bit mask, read 2129 float64', {})

    # exact support, float32 strengths
    A = np.zeros_like(C); A[m] = pos.astype(np.float32)
    yield ('exact_mask_float32_strengths', A, dense_mask + n * 4,
           'float32 rounding of strengths', 'unpack mask, read 2129 float32', {})

    # exact support, b-bit log-quantized strengths
    for b in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16):
        deq, rel, hdr = quantize_log(pos, b)
        A = np.zeros_like(C); A[m] = deq
        yield (f'exact_mask_{b}bit_log_quantized', A,
               dense_mask + math.ceil(n * b / 8) + hdr,
               f'bounded relative strength error <= {rel:.4g}',
               f'unpack mask, read 2129 {b}-bit codes, dequantize on a log10 grid '
               f'defined by 2 stored float64 endpoints',
               dict(max_relative_strength_error=rel))

    # exact support, one strength per strain (row mean of its own positives)
    A = np.zeros_like(C)
    for r in range(C.shape[0]):
        rm = m[r]
        if rm.any():
            A[r, rm] = pos[rows == r].mean()
    yield ('exact_mask_one_float32_per_strain', A, dense_mask + C.shape[0] * 4,
           'all of a strain\'s uptake strengths replaced by that strain\'s mean',
           'unpack mask, read 63 float32, broadcast along each row', {})

    # exact support, a single global strength
    A = np.zeros_like(C); A[m] = pos.mean()
    yield ('exact_mask_one_global_float32', A, dense_mask + 4,
           'every strength replaced by the global mean of positives',
           'unpack mask, read 1 float32, broadcast', {})

    # exact support, binary strengths: the mask alone
    A = np.zeros_like(C); A[m] = 1.0
    yield ('exact_mask_binary_strengths_only', A, dense_mask,
           'all strengths set to 1.0; only the support is transmitted',
           'unpack 6174-bit mask, set every set cell to 1.0', {})

    # pruned support: keep the N strongest links, exact float32 strengths
    order = np.argsort(pos)[::-1]
    for frac in (0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        k = int(round(frac * n))
        keep = order[:k]
        A = np.zeros_like(C)
        A[rows[keep], cols[keep]] = pos[keep].astype(np.float32)
        mb, dm, sp = mask_bytes(k, full_mask=False)
        yield (f'pruned_top{int(frac*100)}pct_support_float32', A, mb + k * 4,
               f'{n - k} of {n} weakest links deleted; kept strengths float32',
               f'read {k} 13-bit cell indices (or the dense mask, whichever is smaller) '
               f'then {k} float32',
               dict(links_kept=k, links_dropped=n - k, mask_encoding_bytes=mb))

    # pruned support with 8-bit quantized strengths
    for frac in (0.75, 0.5, 0.3):
        k = int(round(frac * n))
        keep = order[:k]
        deq, rel, hdr = quantize_log(pos[keep], 8)
        A = np.zeros_like(C)
        A[rows[keep], cols[keep]] = deq
        mb, dm, sp = mask_bytes(k, full_mask=False)
        yield (f'pruned_top{int(frac*100)}pct_support_8bit_quantized', A,
               mb + math.ceil(k * 8 / 8) + hdr,
               f'{n - k} weakest links deleted; kept strengths to 8 bits '
               f'(rel err <= {rel:.4g})',
               f'read {k} cell indices then {k} 8-bit codes and dequantize',
               dict(links_kept=k, max_relative_strength_error=rel,
                    mask_encoding_bytes=mb))


def main(out_jsonl, out_json):
    C, P = sim.matrices()
    ref = sim.evaluate(C, P)
    assert abs(ref['p3_log10_rmse'] - 1.696928102678867) < 1e-12, 'baseline parity failed'
    recs = []
    t0 = time.time()
    with open(out_jsonl, 'w') as fh:
        for name, A, nbytes, loss, dec, extra in build(C):
            r = sim.evaluate(A, P)
            g = lambda k: (float(r[k]) if r.get(k) is not None else None) if k in r else None
            rec = dict(encoding=name, payload_bytes=int(nbytes), loss=loss,
                       decoder_assumptions=dec,
                       n_positive_cells=int((A > 0).sum()),
                       p1_log10_rmse=g('p1_log10_rmse'), p2_log10_rmse=g('p2_log10_rmse'),
                       p3_log10_rmse=g('p3_log10_rmse'), p3_pearson=g('p3_pearson'),
                       p3_spearman=g('p3_spearman'),
                       retained_improvement=g('retained_improvement'),
                       pearson_drop=g('pearson_drop'), sufficient=bool(r.get('sufficient')),
                       model_converged=bool(r.get('model_converged')),
                       nonzero_resources=r.get('nonzero_resources'),
                       zero_consumption_rows=r.get('zero_consumption_rows'),
                       numerical_warning_count=r.get('numerical_warning_count'),
                       evaluated=('p3_log10_rmse' in r),
                       failure=r.get('failure', '') or '',
                       matrix_sha256=r['matrix_sha256'], **extra)
            fh.write(json.dumps(rec, allow_nan=False) + '\n')
            recs.append(rec)
            if rec['retained_improvement'] is None:
                print(f"{name:46s}{nbytes:>8d}B  NOT EVALUABLE  "
                      f"zero_rows={rec['zero_consumption_rows']} {rec['failure'][:40]}")
            else:
                print(f"{name:46s}{nbytes:>8d}B  G={rec['retained_improvement']:+.4f} "
                      f"drop={rec['pearson_drop']:+.4f} suff={str(rec['sufficient']):5s} "
                      f"nz_res={rec['nonzero_resources']}")
    ok = [r for r in recs if r['sufficient']]
    n_failed = sum(1 for r in recs if not r['evaluated'])
    best = min(ok, key=lambda r: r['payload_bytes']) if ok else None
    summary = dict(
        reference=dict(p3_log10_rmse=ref['p3_log10_rmse'],
                       retained_improvement=ref['retained_improvement'],
                       pearson_drop=ref['pearson_drop']),
        frozen_rule=sim.FROZEN_RULE, n_encodings=len(recs), n_sufficient=len(ok),
        n_not_evaluable=n_failed,
        denominator_note='every encoding attempted is kept, including the ones the '
                         'simulator cannot evaluate because a strain lost all its links',
        latent_model_comparator=dict(
            arm='unweighted kS=20 kM=12 threshold_0.5',
            fitted_coefficients=5475,
            float32_bytes=5475 * 4,
            note='the archived information-limited fit that passes the frozen rule'),
        smallest_sufficient_sparse_encoding=best,
        elapsed_seconds=round(time.time() - t0, 2))
    Path(out_json).write_text(json.dumps(summary, indent=2) + '\n')
    print(f"\n{len(ok)}/{len(recs)} encodings pass the frozen rule in {time.time()-t0:.1f}s")
    if best:
        print(f"smallest sufficient sparse encoding: {best['encoding']} at "
              f"{best['payload_bytes']} bytes (G={best['retained_improvement']:.4f})")
        print(f"latent comparator: 21900 bytes -> ratio {21900/best['payload_bytes']:.1f}x larger")


if __name__ == '__main__':
    main(RAW / 'storage_sufficiency.jsonl', AUDIT / 'storage_sufficiency_summary.json')
