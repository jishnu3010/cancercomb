from dataclasses import replace

import pytest
import torch

from blocks.multimodal_drug_encoder import StreamMeanPooling
from cancercombo import CancerCombo
from config import load_config


def test_uniform_mean_and_equal_gradients():
    first = torch.tensor([[1., 6.], [2., 8.]], requires_grad=True)
    second = torch.tensor([[5., 2.], [8., -4.]], requires_grad=True)
    pool = StreamMeanPooling()
    actual, weights = pool(first, second)
    torch.testing.assert_close(actual, torch.tensor([[3., 4.], [5., 2.]]))
    torch.testing.assert_close(weights, torch.full((2, 2), 0.5))
    torch.testing.assert_close(pool(second, first)[0], actual)
    actual.sum().backward()
    for token in (first, second):
        torch.testing.assert_close(token.grad, torch.full_like(token, 0.5))


def test_masked_mean_all_availability_patterns():
    first = torch.tensor([[2.], [4.], [float("nan")], [float("inf")]], requires_grad=True)
    second = torch.tensor([[6.], [float("inf")], [8.], [float("nan")]], requires_grad=True)
    left = torch.tensor([1, 1, 0, 0])
    right = torch.tensor([1, 0, 1, 0])
    pool = StreamMeanPooling()
    actual, weights = pool(first, second, left, right)
    expected_weights = torch.tensor([[.5, .5], [1., 0.], [0., 1.], [0., 0.]])
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(actual, torch.tensor([[4.], [4.], [8.], [0.]]))
    swapped, swapped_weights = pool(second, first, right, left)
    torch.testing.assert_close(actual, swapped)
    torch.testing.assert_close(weights, swapped_weights.flip(1))
    actual.sum().backward()
    torch.testing.assert_close(first.grad, weights[:, :1])
    torch.testing.assert_close(second.grad, weights[:, 1:])


def test_only_pool_parameters_are_removed():
    config, _ = load_config()
    assert config.pooling_mode == "attention"
    original = CancerCombo(config)
    ablated = CancerCombo(replace(config, pooling_mode="mean"))
    original_shapes = {n: p.shape for n, p in original.named_parameters()}
    surviving = {n: shape for n, shape in original_shapes.items()
                 if not n.startswith(("drug_encoder.chem_attn.", "drug_encoder.bio_attn."))}
    assert surviving == {n: p.shape for n, p in ablated.named_parameters()}
    assert sum(p.numel() for p in ablated.parameters() if p.requires_grad) == 5783304
    with pytest.raises(ValueError, match="pooling_mode"):
        CancerCombo(replace(config, pooling_mode="max"))
