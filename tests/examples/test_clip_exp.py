"""Check the split, training objective and retrieval protocol on CPU."""

import pytest
import torch

from tinyexp.examples.vision_language.clip_exp import (
    CAPTIONS,
    HELD_OUT,
    TRAIN_CAPTIONS,
    contrastive_loss,
    recall,
    tokenize,
)


def test_hold_out_combinations_but_train_on_every_word():
    train = tokenize(TRAIN_CAPTIONS)
    test = tokenize(sorted(HELD_OUT))
    assert len(CAPTIONS) == 30 and len(TRAIN_CAPTIONS) == 24 and len(HELD_OUT) == 6
    assert "blue triangle" in HELD_OUT
    assert torch.cat([train, test]).unique(dim=0).size(0) == 30
    assert set(test.flatten().tolist()) <= set(train.flatten().tolist())


def test_matching_pairs_minimize_loss_in_both_directions():
    scores = torch.tensor([[0.8, 0.7], [0.1, 0.9]])
    loss = contrastive_loss(scores)
    assert loss < contrastive_loss(scores.flip(0))
    assert loss == pytest.approx(contrastive_loss(scores.T).item())


def test_recall_keeps_all_candidates_in_both_directions():
    # For query 0 the correct candidate ranks first, then last. In reverse it always ranks second.
    scores = torch.zeros(2, 6, 6)
    scores[:, 0, :] = torch.tensor([[6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6]])
    scores[:, 1, 0] = 7
    queries = torch.arange(6) == 0
    assert recall(scores, queries) == (0.5, 0.5)
    assert recall(scores.transpose(1, 2), queries) == (0.0, 1.0)
