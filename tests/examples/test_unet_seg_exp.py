"""Check the skip ablation, pixel metrics and pix2pix label decoding."""

import torch
from PIL import Image

from tinyexp.examples.image_understanding.unet_seg_exp import UNet, boundary_mask, class_iou, facades


def test_ablation_keeps_initial_weights_and_zeros_only_skip_channels():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        enabled = UNet(skip=True, classes=3)
        torch.manual_seed(42)
        disabled = UNet(skip=False, classes=3)
    torch.testing.assert_close(enabled.state_dict(), disabled.state_dict(), rtol=0, atol=0)
    coarse = torch.ones(1, 2, 2, 2)
    detail = torch.arange(16).view(1, 1, 4, 4).float()
    on, off = enabled.join(coarse, detail), disabled.join(coarse, detail)
    assert torch.equal(on[:, :2], off[:, :2])
    assert torch.equal(on[:, 2:], detail)
    assert torch.count_nonzero(off[:, 2:]) == 0


def test_boundary_uses_four_neighbors_and_iou_counts_false_positives():
    labels = torch.tensor([[[0, 0, 0], [0, 1, 1]]])
    prediction = torch.tensor([[[0, 0, 1], [0, 0, 1]]])
    assert boundary_mask(labels).tolist() == [[[False, True, True], [True, True, True]]]
    torch.testing.assert_close(class_iou(labels, prediction, 2), torch.tensor([3 / 5, 1 / 3]))


def test_facades_uses_photo_as_input_and_decodes_approximate_colors(tmp_path):
    pair = Image.new("RGB", (256, 128), (205, 15, 10))
    pair.paste((3, 50, 252), (128, 0, 192, 128))
    pair.paste((0, 126, 251), (192, 0, 256, 128))
    pair.save(tmp_path / "1.jpg")
    images, labels = facades(tmp_path)
    assert images[0, 0, 32, 32] > 0.75
    assert labels[0, 32, [32, 96]].tolist() == [1, 2]
