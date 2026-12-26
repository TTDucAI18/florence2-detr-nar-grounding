"""CPU unit tests for the Florence-2 Non-Autoregressive DN-DETR head."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PHASE2_DIR = _REPO_ROOT / "phase_2"
if str(_PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(_PHASE2_DIR))

from config import CFG, get_batch_size_for_stage, get_unfreeze_stage  # noqa: E402
from model import (  # noqa: E402
    DetrNarHead,
    FlorenceModel,
    PositionEmbeddingSine2D,
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    giou_matrix,
    sigmoid_focal_loss,
)


class _DummyVisionTower(nn.Module):
    """Minimal DaViT substitute producing unpooled visual feature tokens."""

    def __init__(self, seq_len: int = 576, dim: int = 1024) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.dim = dim
        self.proj = nn.Linear(3, dim)

    def forward_features_unpool(self, pixel_values: torch.Tensor) -> torch.Tensor:
        bsz = pixel_values.size(0)
        pooled = pixel_values.mean(dim=(2, 3))
        token_seed = self.proj(pooled).unsqueeze(1)
        return token_seed.expand(bsz, self.seq_len, self.dim).contiguous()


class _DummyFlorenceBackbone(nn.Module):
    """Minimal Florence-2 mock with vision_tower and config attributes."""

    def __init__(self, seq_len: int = 576, vision_dim: int = 1024, text_dim: int = 768) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vision_config=SimpleNamespace(dim_embed=[128, 256, 512, vision_dim]),
            text_config=SimpleNamespace(d_model=text_dim),
        )
        self.vision_tower = _DummyVisionTower(seq_len=seq_len, dim=vision_dim)
        self.language_model = nn.Linear(text_dim, text_dim)


def test_box_format_roundtrip() -> None:
    xyxy = torch.tensor(
        [[0.1, 0.2, 0.6, 0.8], [0.25, 0.15, 0.75, 0.9]],
        dtype=torch.float32,
    )
    cxcywh = box_xyxy_to_cxcywh(xyxy)
    reconstructed = box_cxcywh_to_xyxy(cxcywh)
    assert torch.allclose(xyxy, reconstructed, atol=1e-6)

    giou = giou_matrix(xyxy, xyxy)
    assert giou.shape == (2, 2)
    assert torch.allclose(torch.diag(giou), torch.ones(2), atol=1e-5)
    assert (giou >= -1.0 - 1e-6).all() and (giou <= 1.0 + 1e-6).all()


@pytest.mark.parametrize("seq_len", [576, 600, 577])
def test_position_embedding_sine_2d_shapes(seq_len: int) -> None:
    pos_gen = PositionEmbeddingSine2D(num_pos_feats=128)
    x = torch.randn(2, seq_len, 256)
    pos = pos_gen(x)
    assert pos.shape == (1, seq_len, 256)
    assert torch.isfinite(pos).all()
    assert not pos.requires_grad


def test_sigmoid_focal_loss_behavior() -> None:
    good_logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0]])
    bad_logits = torch.tensor([[-5.0, 5.0], [5.0, -5.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    loss_good = sigmoid_focal_loss(good_logits, targets, num_boxes=2)
    loss_bad = sigmoid_focal_loss(bad_logits, targets, num_boxes=2)
    loss_zero_boxes = sigmoid_focal_loss(good_logits, targets, num_boxes=0)

    assert torch.isfinite(loss_good) and loss_good > 0
    assert loss_good < loss_bad
    assert torch.isfinite(loss_zero_boxes)


def test_detr_nar_head_inference_and_dn_training() -> None:
    torch.manual_seed(0)
    head = DetrNarHead(
        dim=64,
        num_queries=16,
        num_classes=2,
        num_layers=2,
        dropout=0.0,
        dn_number=3,
    )
    memory = torch.randn(2, 49, 64)

    head.eval()
    with torch.no_grad():
        logits_eval, boxes_eval = head(memory, training=False)
    assert logits_eval.shape == (2, 16, 2)
    assert boxes_eval.shape == (2, 16, 4)
    assert (boxes_eval >= 0.0).all() and (boxes_eval <= 1.0).all()

    head.train()
    gt_boxes = torch.zeros(2, 4, 4)
    gt_boxes[0, 0] = torch.tensor([0.1, 0.1, 0.4, 0.5])
    gt_boxes[0, 1] = torch.tensor([0.5, 0.4, 0.9, 0.8])
    gt_boxes[1, 0] = torch.tensor([0.2, 0.2, 0.7, 0.7])
    gt_cls = torch.full((2, 4), -1, dtype=torch.long)
    gt_cls[0, :2] = 0
    gt_cls[1, :1] = 0

    logits_tr, boxes_tr, loss_dn = head(
        memory, gt_boxes_xyxy=gt_boxes, gt_cls=gt_cls, training=True
    )
    assert logits_tr.shape == (2, 16, 2)
    assert boxes_tr.shape == (2, 16, 4)
    assert torch.isfinite(loss_dn) and loss_dn.item() > 0.0

    loss_dn.backward()
    assert head.dn_query_proj[0].weight.grad is not None
    assert head.bbox_head[-1].weight.grad is not None


def test_dn_attention_mask_blocks_leakage() -> None:
    head = DetrNarHead(
        dim=64,
        num_queries=12,
        num_classes=2,
        num_layers=1,
        dropout=0.0,
        dn_number=4,
    )
    gt_boxes = torch.tensor([[[0.1, 0.1, 0.5, 0.5], [0.4, 0.4, 0.8, 0.8]]])
    gt_cls = torch.tensor([[0, 0]])

    dn_q, dn_targets, attn_mask = head._prepare_dn(
        gt_boxes, gt_cls, bsz=1, device=torch.device("cpu")
    )
    assert dn_q is not None and attn_mask is not None
    num_dn = 2 * 4
    assert dn_q.shape == (1, num_dn, 64)
    assert dn_targets["valid"].sum().item() == num_dn
    assert attn_mask.shape == (12 + num_dn, 12 + num_dn)
    assert attn_mask[:12, 12:].all()
    assert attn_mask[12:, :12].all()
    assert not attn_mask[:12, :12].any()
    assert not attn_mask[12:, 12:].any()


def test_hungarian_loss_and_caption_only_skip() -> None:
    torch.manual_seed(42)
    backbone = _DummyFlorenceBackbone(seq_len=64, vision_dim=128, text_dim=64)
    small_cfg = {
        **CFG,
        "DETR_DIM": 64,
        "NUM_QUERIES": 12,
        "NUM_DETR_LAYERS": 2,
        "DETR_DROPOUT": 0.0,
        "DN_NUMBER": 2,
    }
    model = FlorenceModel(backbone, small_cfg, num_image_tokens=16, text_hidden=64)
    model.eval()

    pv = torch.randn(2, 3, 32, 32)
    logits, pred_xyxy = model.predict_boxes(pv)
    assert logits.shape == (2, 12, 2)
    assert pred_xyxy.shape == (2, 12, 4)

    # Caption-only batch (all gt_cls == -1) must cleanly return 0 loss
    empty_boxes = torch.zeros(2, 4, 4)
    empty_cls = torch.full((2, 4), -1, dtype=torch.long)
    loss_empty = model.forward_ground(pv, empty_boxes, empty_cls, training=True)
    assert torch.isfinite(loss_empty) and loss_empty.item() == 0.0

    # Grounding batch with valid GT boxes returns positive finite loss
    valid_boxes = torch.zeros(2, 4, 4)
    valid_boxes[0, 0] = torch.tensor([0.1, 0.2, 0.5, 0.6])
    valid_boxes[1, 0] = torch.tensor([0.3, 0.3, 0.8, 0.9])
    valid_cls = torch.full((2, 4), -1, dtype=torch.long)
    valid_cls[0, 0] = 0
    valid_cls[1, 0] = 0
    loss_valid = model.forward_ground(pv, valid_boxes, valid_cls, training=True)
    assert torch.isfinite(loss_valid) and loss_valid.item() > 0.0


def test_unfreeze_schedule_and_batch_size_invariants() -> None:
    expected = {
        0: (1, 0, 0, False, False),
        4: (1, 0, 0, False, False),
        5: (2, 1, 0, False, False),
        10: (3, 1, 2, False, True),
        15: (4, 1, 4, True, True),
        49: (4, 1, 4, True, True),
    }
    for ep, (stg, dv, bart, lm_head, cap) in expected.items():
        cfg_s = get_unfreeze_stage(ep)
        assert cfg_s["stage"] == stg
        assert cfg_s["davit_stages"] == dv
        assert cfg_s["bart_layers"] == bart
        assert cfg_s["lm_head"] is lm_head
        assert cfg_s["caption"] is cap

        bs, ga = get_batch_size_for_stage(stg)
        assert bs > 0 and ga > 0
        # Dual-GPU effective batch size remains in [80, 84] across all stages
        assert 80 <= bs * 2 * ga <= 84
