#!/usr/bin/env python3
"""Audit forward Recall@10 over every documented test formula–indication pair.

Reuse the exhaustive scores from task2_select.py block-a test. The same
train-lineage LightGBM pair model (B/a, seed 0) serves all three candidate masks.
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
S3 = HERE / 'results/step3'
TASK2 = HERE / 'results/task2/_work'
TOP = 10


def top_hits(scores, candidates, positives, tie_order):
    hits = []
    for score, candidate, positive in zip(scores, candidates, positives):
        cols = tie_order[candidate[tie_order]]
        order = np.argsort(-score[cols], kind='stable')[:TOP]
        hits.append(positive[cols[order]].sum())
    return np.asarray(hits)


if __name__ == '__main__':
    # The shared loader writes prefix diagnostics at import time.
    with TemporaryDirectory() as scratch:
        os.environ['STEP3_OUT'] = os.path.relpath(scratch, HERE / 'results')
        os.environ['KTKP_SPLIT'] = 'lineage'
        os.environ.pop('KTKP_SPLIT_SALT', None)
        os.environ.pop('KTKP_MONO_SOURCE', None)
        import step3_models as s3
        import numpy as np
        import pandas as pd

    train = s3.spl == 'train'
    test = ~train
    test_idx = np.flatnonzero(test)
    positive = s3.Y[test]
    true_counts = np.array([len(set(s3.G['ind_of'][p])) for p in s3.AF.preCd[test]])
    assert np.all(true_counts > 0)
    assert np.all(s3.spl[test] == 'test')
    labels = s3.G['fi']
    test_labels = labels[labels.preCd.isin(s3.AF.preCd[test])]
    assert len(test_labels.drop_duplicates(['preCd', 'disCd'])) == true_counts.sum()
    # Apply monograph matching before the training-vocabulary restriction.
    in_vocab = set(s3.V)
    matched_any = s3.A3d[:, :, 2].any(1)
    flow = np.zeros((3, 2), dtype=int)
    for p in s3.AF.preCd[test]:
        herbs = s3.herbs_of[p]
        for indication in set(s3.G['ind_of'][p]):
            row = s3.ind_pos[indication]
            category = 0 if s3.A3d[row, herbs, 2].any() else 1 if matched_any[row] else 2
            flow[category, int(indication in in_vocab)] += 1
    assert flow.sum() == true_counts.sum()
    assert flow[:, 1].sum() == positive.sum()

    logits = np.load(TASK2 / 'logit_test.npy')
    assert logits.shape == positive.shape and np.isfinite(logits).all()
    with np.load(TASK2 / 'a_test.npz') as cached:
        np.testing.assert_array_equal(cached['c'], test_idx)
        queries = cached['q']
        np.testing.assert_array_equal(queries, test_idx[positive.sum(1) >= 2])
        # Rebuild the reverse-task aggregation to check the score matrix's order.
        probs = 1 / (1 + np.exp(-logits))
        q_labels = s3.Yf[queries[::31]]
        np.testing.assert_allclose(q_labels @ probs.T / q_labels.sum(1)[:, None],
                                   cached['mean'][::31], rtol=1e-5, atol=1e-7)

    indices, _, base = s3.scores_for(test, train)
    np.testing.assert_array_equal(indices, test_idx)
    own = s3.C[test] >= 1
    mono = np.broadcast_to(s3.MVOC, positive.shape)
    assert np.all(~own | mono)
    hepm = np.zeros_like(logits)
    rr, cc = np.where(own)
    hepm[rr, cc] = s3.hyper_scores(train, test_idx[rr], cc)
    assert flow[0, 1] == (own & positive).sum()
    assert flow[:2, 1].sum() == (mono & positive).sum()
    scores = {'LightGBM': logits, 'Frequency': base['i_freq'],
              '20-neighbour context': base['iv_context'], 'HEPM-inspired enrichment': hepm}

    families, fam_index = np.unique(s3.fam_id[test], return_inverse=True)
    aggregate = lambda values: np.bincount(fam_index, weights=values, minlength=len(families))
    weights = s3.boot_w(len(families), 2000, s3.SEED + 7)
    boot_total = weights @ aggregate(true_counts)
    tie_order = np.random.default_rng(s3.SEED).permutation(s3.nV)
    catalog = pd.read_csv(S3 / 'candidate_sets.tsv', sep='\t').set_index(['scope', 'set'])
    rows = []
    for name, candidates in [('b', own), ('c', mono), ('a', np.ones_like(positive))]:
        n_candidates = candidates.sum(1)
        reachable = (candidates & positive).sum(1)
        capacity = np.minimum(n_candidates, TOP)
        assert n_candidates.sum() == catalog.loc[('test', name), 'n_pairs']
        assert reachable.sum() == catalog.loc[('test', name), 'n_pos']
        expected_random = reachable * capacity / np.maximum(n_candidates, 1)
        hits_by_method = {key: top_hits(score, candidates, positive, tie_order) for key, score in scores.items()}
        hits_by_method['Random expectation'] = expected_random
        for method, hits in hits_by_method.items():
            assert np.all(hits <= np.minimum(capacity, reachable) + 1e-12)
            lo, hi = np.percentile((weights @ aggregate(hits)) / boot_total, [2.5, 97.5])
            rows.append(dict(set=name, method=method, test_formulas=len(test_idx), test_lineages=len(families),
                             candidate_pairs=n_candidates.sum(), formulas_with_candidates=np.count_nonzero(n_candidates),
                             formulas_with_reachable_positives=np.count_nonzero(reachable), all_positives=true_counts.sum(),
                             reachable_positives=reachable.sum(), oracle_top10_positives=np.minimum(TOP, reachable).sum(),
                             top10_positives=hits.sum(), recall_at_10=hits.sum() / true_counts.sum(),
                             recall_at_10_lo=lo, recall_at_10_hi=hi,
                             conditional_recall_at_10=hits.sum() / reachable.sum()))
    pd.DataFrame(rows).to_csv(S3 / 'indication_recall_at_10.tsv', sep='\t', index=False, float_format='%.8f')
    pd.DataFrame(dict(monograph_match=['own herbs', 'other herbs only', 'no monograph'],
                      in_train_vocabulary=flow[:, 1], outside_train_vocabulary=flow[:, 0],
                      all_documented_positives=flow.sum(1))).to_csv(
                          S3 / 'indication_denominator_flow.tsv', sep='\t', index=False)
