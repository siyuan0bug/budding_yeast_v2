from types import SimpleNamespace

import numpy as np
import pytest
import torch

from budding_yeast_v2.utils.sampling.ours import compass_lite as lite
from budding_yeast_v2.utils.sampling.ours.compass_r57 import combine, METHODS


def test_rank_product_only_permutes_interaction_within_matched_strata():
    g = [(90, 3, True)]*4 + [(150, 3, True)]*2 + [(90, 3, False)]
    i = np.array([4., 1., 3., 2., 99., 99., np.nan])
    t = np.array([1., 2., 2., 3., 5., 3., np.nan])
    ri = np.array([.875, .125, .625, .375, .5, .5, 0])
    rt = np.array([.125, .5, .5, .875, .75, .25, 0])
    np.testing.assert_array_equal(combine(g, i, t, 42, 'itv')[0], ri*rt)
    np.testing.assert_array_equal(combine(g, i, t, 42, 'tv')[0], rt)
    shuffled, meta = combine(g, i, t, 42, 'perm_i')
    np.testing.assert_array_equal(np.sort(shuffled[:4]/rt[:4]), np.sort(ri[:4]))
    np.testing.assert_array_equal(shuffled[4:], (ri*rt)[4:])
    assert meta['interaction_ranks_changed'] > 0
    np.testing.assert_array_equal(shuffled, combine(g, i, t, 42, 'perm_i')[0])


def test_joint_tv_uses_same_pass_as_decoded_contrast():
    panel = SimpleNamespace(params=np.arange(4)[:, None], initial=np.zeros((4, 1)))
    class Model:
        normalization = SimpleNamespace(decode=lambda a: a.square())
        def batches(self, view, physical):
            assert not physical and len(view.ids) == 4
            for start in (0, 2):
                v = torch.arange(start, start+2).float()[:, None, None]
                yield start, v*torch.tensor([0., 1., 0.])
    scores, tv = np.zeros(2), np.zeros(2)
    assert lite._predict({1:panel, 0:panel}, Model(), [1.], scores, tv) == 4
    np.testing.assert_allclose(scores, 4/np.sqrt(3))
    np.testing.assert_allclose(tv, 6)


@pytest.mark.parametrize('method', METHODS)
def test_only_full_mutation_shards(method):
    cfg = SimpleNamespace(candidate_window='disjoint_shard', candidate_pool_size=None)
    lite.validate(method, 'mutation', cfg)
    with pytest.raises(ValueError):
        lite.validate(method, 'lhs', cfg)


def test_r59_ignores_interaction_while_retaining_template_and_tv():
    method = 'compass_r59_generate_tv_only'
    assert lite.GEN[method] is False
    groups = [(90, 2, True)]*3 + [(90, 2, False)]
    tv = np.array([3., 1., 2., np.nan])
    for interaction in (np.arange(4.), np.arange(4.)[::-1]):
        scores, _ = combine(groups, interaction, tv, 42, lite.GEN_SCORES[method])
        np.testing.assert_allclose(scores, [5/6, 1/6, 1/2, 0.])
