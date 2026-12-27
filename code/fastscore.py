"""Exact, fast replica of the EPIC scorer metrics.

prauc     = sklearn.metrics.average_precision_score(gt > 0, pred)
spearman  = scipy.stats.pearsonr(rankdata(pred[gt>0], 'dense'),
                                 rankdata(gt[gt>0],  'dense')).statistic

For quantised predictions (5 decimals -> 100001 levels) average precision is
computed from a level histogram, which is exact and needs no global sort.
"""
import numpy as np

SCALE = 100_000


def quantise(pred, scale=SCALE):
    """Predictions -> integer levels 0..scale (what the submission file holds)."""
    return np.rint(np.clip(pred, 0.0, 1.0) * scale).astype(np.int32)


def prauc_from_levels(levels, labels, scale=SCALE):
    """Average precision, ties handled as sklearn does (group equal scores)."""
    nbin = scale + 1
    pos = np.bincount(levels[labels], minlength=nbin).astype(np.int64)
    tot = np.bincount(levels, minlength=nbin).astype(np.int64)
    P = int(pos.sum())
    if P == 0:
        return 0.0
    # descending score order
    tp = np.cumsum(pos[::-1])
    n = np.cumsum(tot[::-1])
    keep = np.diff(np.concatenate([[0], n])) > 0      # levels that occur
    tp, n = tp[keep], n[keep]
    recall = tp / P
    precision = tp / n
    dr = np.diff(np.concatenate([[0.0], recall]))
    return float(np.clip((dr * precision).sum(), 0.0, 1.0))


def dense_rank(x):
    u, inv = np.unique(x, return_inverse=True)
    return (inv + 1).astype(np.float64)


def spearman_dense(pred_pos, gt_pos):
    if len(pred_pos) < 2:
        return 0.0
    a, b = dense_rank(pred_pos), dense_rank(gt_pos)
    if a.min() == a.max() or b.min() == b.max():
        return 0.0
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return 0.0 if d == 0 else float(np.clip((a @ b) / d, -1.0, 1.0))


def score(pred, gt, mask=None, quantised=True):
    """pred float array, gt count array, optional bool mask. -> dict"""
    if mask is not None:
        pred, gt = pred[mask], gt[mask]
    levels = quantise(pred) if quantised else None
    labels = gt > 0
    out = {}
    if quantised:
        out['prauc'] = prauc_from_levels(levels, labels)
        out['spearman'] = spearman_dense(levels[labels], gt[labels])
    else:
        from sklearn.metrics import average_precision_score
        out['prauc'] = float(average_precision_score(labels, pred))
        out['spearman'] = spearman_dense(pred[labels], gt[labels])
    return out
