"""Exact donor rankings within and across original blocks, with paired block resampling."""
from dataclasses import dataclass

import numpy as np
from numba import njit


METRICS = ("same_block", "different_block", "single_balanced", "pairing_gain")


@dataclass
class Statistics:
    point: np.ndarray             # reader, condition (last = pooled), metric
    lo95: np.ndarray
    hi95: np.ndarray
    bootstrap: np.ndarray         # draw, reader, condition (last = pooled), metric
    block_values: np.ndarray      # reader, block, condition, metric
    rank_counts: np.ndarray       # reader, condition, same/different, win/tie/total
    cross_by_block: np.ndarray    # reader, block, condition, A/B anchor, win/tie
    paired_class: np.ndarray      # reader, block, condition; win/tie/loss = +1/0/-1
    single_class: np.ndarray      # reader, block, condition, donor; correct/tie/wrong = +1/0/-1
    degenerate_draws: int


def _class(margins, tolerance):
    return (margins > tolerance).astype(np.int8) - (margins < -tolerance).astype(np.int8)


@njit
def _rank_bounds(anchor, sorted_other, tolerance):
    """Counts strictly below the tie band and at or below its upper limit.

    Subtract in the same order as the direct margin. Comparing against a rounded
    score plus/minus tolerance can change the classification right on a boundary.
    """
    n = len(anchor)
    below = np.empty(n, np.int32)
    through = np.empty(n, np.int32)
    for i in range(n):
        left, right = 0, n
        while left < right:
            middle = (left + right) // 2
            if anchor[i] - sorted_other[middle] > tolerance:
                left = middle + 1
            else:
                right = middle
        below[i] = left
        right = n
        while left < right:
            middle = (left + right) // 2
            if anchor[i] - sorted_other[middle] >= -tolerance:
                left = middle + 1
            else:
                right = middle
        through[i] = left
    return below, through


@njit
def _weighted_metrics(weights, order, below, through, paired_credit2, single_credit2):
    """Evaluate exact ratios under integer block multiplicities. Score credits are doubled."""
    draws, blocks = weights.shape
    readers, conditions, _ = order.shape
    output = np.empty((draws, readers, conditions+1, 4))
    prefix = np.empty(blocks+1, dtype=np.int64)
    prefix[0] = 0
    for d in range(draws):
        w = weights[d]
        total = w.sum()
        # Identical original blocks are ineligible even if the bootstrap drew multiple copies.
        different_pairs = total * total
        for i in range(blocks):
            different_pairs -= w[i] * w[i]
        for r in range(readers):
            for c in range(conditions):
                for k in range(blocks):
                    prefix[k+1] = prefix[k] + w[order[r,c,k]]
                same, independent, single = 0, 0, 0
                for i in range(blocks):
                    own = paired_credit2[r,c,i]
                    same += w[i] * own
                    independent += w[i] * (prefix[below[r,c,i]] + prefix[through[r,c,i]] - w[i] * own)
                    single += w[i] * single_credit2[r,c,i]
                matched = same / (2 * total)
                crossed = independent / (2 * different_pairs)
                output[d,r,c,0] = matched
                output[d,r,c,1] = crossed
                output[d,r,c,2] = single / (4 * total)
                output[d,r,c,3] = matched - crossed
            for metric in range(4):
                output[d,r,conditions,metric] = output[d,r,:conditions,metric].mean()
    return output


def analyze_scores(scores, thresholds, *, draws, seed, tolerance=1e-10):
    """Accept A/B physical donor scores with shape (reader, block, condition, donor).

    The return object preserves condition order; its last condition on each summary
    is the unweighted mean of the physical conditions. Two-sided intervals are
    pointwise 2.5% and 97.5% percentiles of the specified joint bootstrap.
    """
    scores = np.asarray(scores, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if scores.ndim != 4 or scores.shape[3] != 2:
        raise ValueError("Expected reader, block, condition and two physical donors.")
    readers, blocks, conditions, _ = scores.shape
    if not (readers >= 1 and blocks >= 2 and conditions >= 1 and draws > 0):
        raise ValueError("Need two or more blocks, at least one reader, condition and bootstrap draw.")
    if thresholds.shape != (readers,) or not np.isfinite(scores).all() or not np.isfinite(thresholds).all():
        raise ValueError("Scores and one threshold per reader must be finite.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tie tolerance must be finite and nonnegative.")

    paired = _class(scores[...,0] - scores[...,1], tolerance)
    single = _class(scores - thresholds[:,None,None,None], tolerance)
    single[...,1] *= -1   # A score below the threshold correctly identifies a physical B donor.
    paired2 = np.ascontiguousarray((paired + 1).transpose(0,2,1))
    single2 = np.ascontiguousarray((single + 1).sum(axis=3).transpose(0,2,1))
    order = np.empty((readers, conditions, blocks), dtype=np.int32)
    below = np.empty_like(order)
    through = np.empty_like(order)
    records = np.empty((readers, blocks, conditions, 2, 2), dtype=np.int32)
    counts = np.empty((readers, conditions, 2, 3), dtype=np.int64)
    for r in range(readers):
        for c in range(conditions):
            a, b = scores[r,:,c].T
            sort_b = np.argsort(b, kind="stable")
            order[r,c] = sort_b
            low, high = _rank_bounds(a, b[sort_b], tolerance)
            below[r,c], through[r,c] = low, high
            reverse_low, reverse_high = _rank_bounds(b, np.sort(a), tolerance)
            own_win = paired[r,:,c] == 1
            own_tie = paired[r,:,c] == 0
            anchor_a = records[r,:,c,0,:]
            anchor_b = records[r,:,c,1,:]
            anchor_a[:,0], anchor_a[:,1] = low - own_win, high - low - own_tie
            anchor_b[:,0], anchor_b[:,1] = blocks - reverse_high - own_win, reverse_high - reverse_low - own_tie
            np.testing.assert_array_equal(anchor_a.sum(axis=0), anchor_b.sum(axis=0))
            counts[r,c,0] = [own_win.sum(), own_tie.sum(), blocks]
            counts[r,c,1] = [anchor_a[:,0].sum(), anchor_a[:,1].sum(), blocks*(blocks-1)]

    block_values = np.empty((readers, blocks, conditions, len(METRICS)))
    block_values[...,0] = (paired + 1) / 2
    # Each block anchors both donors in turn; both cross-block margins have the same overall mean.
    block_values[...,1] = (records[...,0] + .5*records[...,1]).mean(axis=3) / (blocks-1)
    block_values[...,2] = (single + 1).mean(axis=3) / 2
    block_values[...,3] = block_values[...,0] - block_values[...,1]
    point = _weighted_metrics(np.ones((1, blocks), np.int64), order, below, through, paired2, single2)[0]
    np.testing.assert_allclose(block_values.mean(axis=1), point[:,:conditions], atol=2e-13, rtol=0)

    rng = np.random.default_rng(seed)
    boot = np.empty((draws, readers, conditions+1, len(METRICS)))
    accepted = discarded = 0
    while accepted < draws:
        batch = min(32, draws - accepted)
        sample = rng.integers(blocks, size=(batch, blocks))
        offset = np.arange(batch, dtype=np.int64)[:,None] * blocks
        weights = np.bincount((sample + offset).ravel(), minlength=batch*blocks).reshape(batch, blocks)
        # This can occur in tiny validation examples, where no distinct original pair remains.
        valid = np.count_nonzero(weights, axis=1) >= 2
        nvalid = int(valid.sum())
        if nvalid:
            boot[accepted:accepted+nvalid] = _weighted_metrics(
                weights[valid].astype(np.int64, copy=False), order, below, through, paired2, single2)
            accepted += nvalid
        discarded += batch - nvalid
    low, high = np.quantile(boot, [.025,.975], axis=0)
    return Statistics(point, low, high, boot, block_values, counts, records, paired, single, discarded)
