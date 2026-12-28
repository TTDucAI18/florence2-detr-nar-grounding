"""CPU unit tests for new M2A/M3 components: model toggles, density benchmark, ablation helpers, and secret scanner."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PHASE2_DIR = _REPO_ROOT / "phase_2"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_PHASE2_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ablate
import benchmark_density
import check_secrets
from config import CFG
from model import DetrNarHead, FlorenceModel, sigmoid_focal_loss


class _DummyVisionTower(nn.Module):
    """Minimal DaViT substitute producing deterministic unpooled tokens."""

    def __init__(self, seq_len: int = 64, dim: int = 128) -> None:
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

    def __init__(self, seq_len: int = 64, vision_dim: int = 128, text_dim: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vision_config=SimpleNamespace(dim_embed=[32, 64, 96, vision_dim]),
            text_config=SimpleNamespace(d_model=text_dim),
        )
        self.vision_tower = _DummyVisionTower(seq_len=seq_len, dim=vision_dim)
        self.language_model = nn.Linear(text_dim, text_dim)


def _make_small_model(**kwargs: object) -> FlorenceModel:
    torch.manual_seed(123)
    backbone = _DummyFlorenceBackbone(seq_len=64, vision_dim=128, text_dim=64)
    small_cfg = {
        **CFG,
        "DETR_DIM": 64,
        "NUM_QUERIES": 12,
        "NUM_DETR_LAYERS": 2,
        "DETR_DROPOUT": 0.0,
        "DN_NUMBER": 2,
    }
    return FlorenceModel(backbone, small_cfg, num_image_tokens=16, text_hidden=64, **kwargs)


# ── phase_2/model.py toggles & focal_alpha ─────────────────────────────────

def test_focal_alpha_parameterization_and_defaults() -> None:
    logits = torch.zeros(2, 2)
    # Use asymmetric foreground/background counts so alpha shifts total focal loss
    asym_targets = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    loss_default = sigmoid_focal_loss(logits, asym_targets, num_boxes=1)
    loss_a25 = sigmoid_focal_loss(logits, asym_targets, num_boxes=1, alpha=0.25)
    loss_a75 = sigmoid_focal_loss(logits, asym_targets, num_boxes=1, alpha=0.75)

    assert torch.allclose(loss_default, loss_a25, atol=1e-6)
    assert not torch.allclose(loss_a25, loss_a75, atol=1e-4)
    # All-foreground targets scale linearly by alpha (0.75 / 0.25 == 3.0)
    all_fg = torch.ones_like(logits)
    fg_25 = sigmoid_focal_loss(logits, all_fg, num_boxes=2, alpha=0.25)
    fg_75 = sigmoid_focal_loss(logits, all_fg, num_boxes=2, alpha=0.75)
    assert torch.allclose(fg_75, 3.0 * fg_25, atol=1e-6)

    m_default = _make_small_model()
    m_a75 = _make_small_model(focal_alpha=0.75)
    assert m_default.focal_alpha == pytest.approx(0.25)
    assert m_default.detr.focal_alpha == pytest.approx(0.25)
    assert m_a75.focal_alpha == pytest.approx(0.75)
    assert m_a75.detr.focal_alpha == pytest.approx(0.75)

    pv = torch.randn(2, 3, 32, 32)
    gt_boxes = torch.zeros(2, 4, 4)
    gt_boxes[0, 0] = torch.tensor([0.1, 0.1, 0.5, 0.5])
    gt_boxes[1, 0] = torch.tensor([0.2, 0.2, 0.7, 0.8])
    gt_cls = torch.full((2, 4), -1, dtype=torch.long)
    gt_cls[0, 0] = 0
    gt_cls[1, 0] = 0

    m_default.train()
    m_a75.train()
    torch.manual_seed(7)
    loss_25 = m_default.forward_ground(pv, gt_boxes, gt_cls, training=True)
    torch.manual_seed(7)
    loss_75 = m_a75.forward_ground(pv, gt_boxes, gt_cls, training=True)
    assert not torch.isclose(loss_25, loss_75, atol=1e-4)

    # Also verify _dn_loss and _hungarian_loss directly respond to focal_alpha
    logits_dn = torch.tensor([[[-3.0, -3.0], [-3.0, -3.0]]])
    boxes_dn = torch.full((1, 2, 4), 0.5)
    dn_targets = {
        "valid": torch.tensor([[True, True]]),
        "boxes_cxcywh": torch.full((1, 2, 4), 0.5),
        "boxes_xyxy": torch.tensor([[[0.25, 0.25, 0.75, 0.75], [0.25, 0.25, 0.75, 0.75]]]),
        "classes": torch.tensor([[0, 0]]),
    }
    dn_25 = m_default.detr._dn_loss(logits_dn, boxes_dn, dn_targets)
    dn_75 = m_a75.detr._dn_loss(logits_dn, boxes_dn, dn_targets)
    assert dn_75.item() > dn_25.item()

    h_logits = torch.full((1, 12, 2), -3.0)
    h_boxes = torch.full((1, 12, 4), 0.5)
    h_25 = m_default._hungarian_loss(h_logits, h_boxes, gt_boxes[:1], gt_cls[:1])
    h_75 = m_a75._hungarian_loss(h_logits, h_boxes, gt_boxes[:1], gt_cls[:1])
    assert h_75.item() > h_25.item()


def test_cls_loss_type_ce_and_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unknown cls_loss_type"):
        DetrNarHead(dim=64, num_queries=8, num_classes=2, num_layers=1, dropout=0.0, cls_loss_type="invalid")

    with pytest.raises(ValueError, match="Unknown cls_loss_type"):
        _make_small_model(cls_loss_type="hinge")

    model = _make_small_model(cls_loss_type="ce")
    model.train()
    pv = torch.randn(2, 3, 32, 32)
    gt_boxes = torch.zeros(2, 4, 4)
    gt_boxes[0, 0] = torch.tensor([0.1, 0.2, 0.6, 0.7])
    gt_boxes[1, 0] = torch.tensor([0.2, 0.1, 0.8, 0.9])
    gt_cls = torch.full((2, 4), -1, dtype=torch.long)
    gt_cls[0, 0] = 0
    gt_cls[1, 0] = 0

    loss_ce = model.forward_ground(pv, gt_boxes, gt_cls, training=True)
    assert torch.isfinite(loss_ce) and loss_ce.item() > 0.0
    loss_ce.backward()

    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    fg_ce = model.get_fg_probs(logits)
    assert torch.allclose(fg_ce, logits.softmax(dim=-1)[..., 0], atol=1e-6)

    # Mutating cls_loss_type to invalid value must raise inside _dn_loss and _hungarian_loss
    model.detr.cls_loss_type = "bad"
    with pytest.raises(ValueError, match="Unknown cls_loss_type"):
        model.detr._dn_loss(
            torch.zeros(1, 1, 2),
            torch.full((1, 1, 4), 0.5),
            {
                "valid": torch.tensor([[True]]),
                "boxes_cxcywh": torch.full((1, 1, 4), 0.5),
                "boxes_xyxy": torch.tensor([[[0.25, 0.25, 0.75, 0.75]]]),
                "classes": torch.tensor([[0]]),
            },
        )
    model.cls_loss_type = "bad"
    with pytest.raises(ValueError, match="Unknown cls_loss_type"):
        model._hungarian_loss(torch.zeros(1, 12, 2), torch.full((1, 12, 4), 0.5), gt_boxes[:1], gt_cls[:1])


def test_use_dn_false_skips_dn_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    head = DetrNarHead(dim=64, num_queries=10, num_classes=2, num_layers=1, dropout=0.0, use_dn=False)
    head.train()

    def _forbid_prepare_dn(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("_prepare_dn should not be called when use_dn=False")

    monkeypatch.setattr(head, "_prepare_dn", _forbid_prepare_dn)
    memory = torch.randn(2, 16, 64)
    gt_boxes = torch.tensor([[[0.1, 0.1, 0.4, 0.4]], [[0.2, 0.2, 0.6, 0.6]]])
    gt_cls = torch.tensor([[0], [0]])

    logits, boxes, loss_dn = head(memory, gt_boxes_xyxy=gt_boxes, gt_cls=gt_cls, training=True)
    assert logits.shape == (2, 10, 2)
    assert boxes.shape == (2, 10, 4)
    assert loss_dn.item() == 0.0


def test_use_pos_embed_toggle_and_cfg_fallback() -> None:
    m_with = _make_small_model(use_pos_embed=True)
    m_without = _make_small_model(use_pos_embed=False)
    m_without.load_state_dict(m_with.state_dict())
    m_with.eval()
    m_without.eval()

    pv = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        vt = m_without._vision_forward(pv)
        expected_no_pos = m_without.linear_proj(vt)
        tok_without, _ = m_without.encode_image_tokens(pv)
        tok_with, _ = m_with.encode_image_tokens(pv)

    assert torch.allclose(tok_without, expected_no_pos, atol=1e-6)
    assert not torch.allclose(tok_with, tok_without, atol=1e-4)

    # Config-dict flags honored when explicit kwargs are omitted
    backbone = _DummyFlorenceBackbone(seq_len=64, vision_dim=128, text_dim=64)
    cfg_override = {
        **CFG,
        "DETR_DIM": 64,
        "NUM_QUERIES": 8,
        "NUM_DETR_LAYERS": 1,
        "DETR_DROPOUT": 0.0,
        "USE_POS_EMBED": False,
        "USE_DN": False,
        "CLS_LOSS_TYPE": "ce",
        "FOCAL_ALPHA": 0.75,
    }
    m_cfg = FlorenceModel(backbone, cfg_override, num_image_tokens=16, text_hidden=64)
    assert m_cfg.use_pos_embed is False
    assert m_cfg.use_dn is False
    assert m_cfg.cls_loss_type == "ce"
    assert m_cfg.focal_alpha == pytest.approx(0.75)


# ── phase_2/benchmark_density.py pure-CPU helpers ─────────────────────────

@pytest.mark.parametrize(
    ("gt_count", "expected_stratum"),
    [(1, "1-5"), (5, "1-5"), (6, "6-15"), (15, "6-15"), (16, ">15"), (42, ">15")],
)
def test_assign_stratum_buckets(gt_count: int, expected_stratum: str) -> None:
    assert benchmark_density.STRATA_ORDER == ["1-5", "6-15", ">15"]
    assert benchmark_density.assign_stratum(gt_count) == expected_stratum


def test_match_coco_category_and_precision() -> None:
    cat_dict = {"person": 1, "traffic light": 10, "dog": 18}
    assert benchmark_density.match_coco_category("Person ", cat_dict) == 1
    assert benchmark_density.match_coco_category("brown dog", cat_dict) == 18
    assert benchmark_density.match_coco_category("spaceship", cat_dict) is None

    dtype, name = benchmark_density.select_precision(torch.device("cpu"))
    assert dtype == torch.float32 and name == "float32"


def test_stratified_indices_and_coco_metrics_native_vs_1000() -> None:
    records = []
    img_id = 1
    for count in ([2] * 5) + ([8] * 5) + ([20] * 4):
        records.append({
            "image_id": img_id,
            "width": 640,
            "height": 480,
            "annotations": [
                {"bbox": [10.0, 20.0, 100.0, 80.0], "category_id": 1, "area": 8000.0}
                for _ in range(count)
            ],
            "gt_count": count,
            "stratum": benchmark_density.assign_stratum(count),
        })
        img_id += 1

    idx_a = benchmark_density.build_stratified_indices(records, per_stratum=2, seed=42)
    idx_b = benchmark_density.build_stratified_indices(records, per_stratum=2, seed=42)
    assert idx_a == idx_b
    # 2 from 1-5 + 2 from 6-15 + ALL 4 from >15
    assert len(idx_a) == 8
    assert all(i in idx_a for i in range(10, 14))

    imgs_nat, imgs_1k, gt_agn_nat, gt_80_nat, gt_agn_1k = benchmark_density.build_gt_dicts(
        records, [0, 10]
    )
    assert len(imgs_nat) == 2 and imgs_nat[0]["width"] == 640
    assert imgs_1k[0]["width"] == 1000 and imgs_1k[0]["height"] == 1000
    assert all(ann["category_id"] == 0 for ann in gt_agn_nat)
    assert all(ann["category_id"] == 1 for ann in gt_80_nat)
    assert gt_agn_1k[0]["bbox"][0] == pytest.approx((10.0 / 640.0) * 1000.0)

    agn_cats = [{"id": 0, "name": "object"}]
    perfect_preds = [
        {"image_id": ann["image_id"], "category_id": 0, "bbox": ann["bbox"], "score": 0.99}
        for ann in gt_agn_nat
    ]
    res = benchmark_density.compute_coco_metrics(imgs_nat, gt_agn_nat, perfect_preds, agn_cats)
    assert res["mAP"] == pytest.approx(100.0, abs=1e-3)
    assert res["AP50"] == pytest.approx(100.0, abs=1e-3)

    empty_res = benchmark_density.compute_coco_metrics(imgs_nat, gt_agn_nat, [], agn_cats)
    assert empty_res["mAP"] == 0.0


def test_latency_aggregation_scaling_and_speedups() -> None:
    nar_per_img = {
        1: {"model_ms": 20.0, "e2e_ms": 22.0, "gt_count": 2, "stratum": "1-5"},
        2: {"model_ms": 20.0, "e2e_ms": 22.0, "gt_count": 10, "stratum": "6-15"},
        3: {"model_ms": 20.0, "e2e_ms": 22.0, "gt_count": 20, "stratum": ">15"},
    }
    ar_per_img = {
        1: {"model_ms": 100.0, "e2e_ms": 105.0, "tokens": 20, "gt_count": 2, "stratum": "1-5"},
        2: {"model_ms": 260.0, "e2e_ms": 265.0, "tokens": 100, "gt_count": 10, "stratum": "6-15"},
        3: {"model_ms": 460.0, "e2e_ms": 465.0, "tokens": 200, "gt_count": 20, "stratum": ">15"},
    }
    nar_agg = benchmark_density.aggregate_latency_by_stratum(nar_per_img)
    ar_agg = benchmark_density.aggregate_latency_by_stratum(ar_per_img)

    assert nar_agg["scaling_model_ms_vs_k"]["slope"] == pytest.approx(0.0)
    assert ar_agg["scaling_model_ms_vs_k"]["slope"] == pytest.approx(20.0, abs=1e-5)
    assert ar_agg["scaling_model_ms_vs_k"]["r"] == pytest.approx(1.0, abs=1e-5)
    assert ar_agg["scaling_tokens_vs_k"]["slope"] == pytest.approx(10.0, abs=1e-5)

    speedups = benchmark_density.compute_speedups(ar_agg, nar_agg)
    assert speedups["1-5"]["model_speedup"] == pytest.approx(5.0)
    assert speedups[">15"]["model_speedup"] == pytest.approx(23.0)


# ── phase_2/ablate.py pure-CPU helpers ────────────────────────────────────

def test_ablate_schedule_amp_and_defaults() -> None:
    assert ablate.detect_amp_setup(torch.device("cpu")) == (False, torch.float32, False, "fp32_cpu")

    schedule = ablate.build_progressive_schedule(16)
    expected_stages = {0: 1, 3: 1, 4: 2, 7: 2, 8: 3, 11: 3, 12: 4, 15: 4}
    for ep, stg in expected_stages.items():
        assert ablate.get_stage_for_epoch(schedule, ep)["stage"] == stg

    # Verify CLI default --focal_alpha_s12 == 0.75 in phase_2/ablate.py
    tree = ast.parse((_PHASE2_DIR / "ablate.py").read_text(encoding="utf-8"))
    found_default = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--focal_alpha_s12"
        ):
            for kw in node.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    found_default = kw.value.value
    assert found_default == pytest.approx(0.75)


def test_ablate_sharded_memmap_and_vt_forward(tmp_path: Path) -> None:
    s1_path = tmp_path / "s1.dat"
    s2_path = tmp_path / "s2.dat"
    mm1 = np.memmap(s1_path, dtype=np.float16, mode="w+", shape=(3, 4))
    mm1[:] = np.arange(12, dtype=np.float16).reshape(3, 4)
    mm1.flush()
    mm2 = np.memmap(s2_path, dtype=np.float16, mode="w+", shape=(2, 4))
    mm2[:] = np.arange(12, 20, dtype=np.float16).reshape(2, 4)
    mm2.flush()

    sharded = ablate.ShardedMemmap([
        (3, 5, np.memmap(s2_path, dtype=np.float16, mode="r", shape=(2, 4))),
        (0, 3, np.memmap(s1_path, dtype=np.float16, mode="r", shape=(3, 4))),
    ])
    assert np.allclose(sharded[0], np.array([0, 1, 2, 3], dtype=np.float16))
    assert np.allclose(sharded[4], np.array([16, 17, 18, 19], dtype=np.float16))
    with pytest.raises(IndexError):
        _ = sharded[5]

    model = _make_small_model(focal_alpha=0.75)
    batch = ablate.vt_collate_fn([
        {
            "image_id": 1,
            "width": 100,
            "height": 100,
            "vt": torch.randn(64, 128),
            "boxes": torch.tensor([[0.1, 0.1, 0.5, 0.5]]),
            "boxes_xywh_px": [[10.0, 10.0, 40.0, 40.0]],
            "areas_px": [1600.0],
            "classes": torch.tensor([0]),
        },
        {
            "image_id": 2,
            "width": 100,
            "height": 100,
            "vt": torch.randn(64, 128),
            "boxes": torch.tensor([[0.2, 0.2, 0.8, 0.8]]),
            "boxes_xywh_px": [[20.0, 20.0, 60.0, 60.0]],
            "areas_px": [3600.0],
            "classes": torch.tensor([0]),
        },
    ])
    loss = ablate.forward_ground_from_vt(model, batch["vt"], batch["gt_boxes"], batch["gt_cls"], training=True)
    assert torch.isfinite(loss) and loss.item() > 0.0
    logits, xyxy = ablate.predict_boxes_from_vt(model, batch["vt"])
    assert logits.shape == (2, 12, 2) and xyxy.shape == (2, 12, 4)


# ── scripts/check_secrets.py tests ────────────────────────────────────────

def test_check_secrets_clean_actual_repo() -> None:
    assert check_secrets.scan_repo(_REPO_ROOT) == []
    proc = subprocess.run(
        [sys.executable, str(_SCRIPTS_DIR / "check_secrets.py"), "--repo-root", str(_REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_check_secrets_detects_violations_and_ignores_gitignored(tmp_path: Path) -> None:
    subprocess.run(["git", "-C", str(tmp_path), "init"], check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("data/\n*.pth\n", encoding="utf-8")

    # Ignored data/ and .pth should be clean when untracked
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ignored.txt").write_text("ok", encoding="utf-8")
    (tmp_path / "ignored.pth").write_bytes(b"weights")
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", ".gitignore", "clean.py"], check=True, capture_output=True)
    assert check_secrets.scan_repo(tmp_path) == []

    # Fake token built dynamically so this test file stays clean
    fake_token = "KGAT" + "_" + ("a" * 32)
    (tmp_path / "leak.txt").write_text(f"token = {fake_token}\n", encoding="utf-8")
    # Force-track a .pth file and a data/ file
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", "ignored.pth", "data/ignored.txt"], check=True, capture_output=True)

    violations = check_secrets.scan_repo(tmp_path)
    joined = "\n".join(violations)
    assert "leak.txt:1" in joined
    assert "ignored.pth" in joined
    assert "data/ignored.txt" in joined

    proc = subprocess.run(
        [sys.executable, str(_SCRIPTS_DIR / "check_secrets.py"), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
