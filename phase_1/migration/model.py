"""
Florence-2 DETR NAR Grounding Head - Model Architecture
=========================================================
Contains:
  - PositionEmbeddingSine2D  : 2D sinusoidal positional embeddings
  - DetrNarHead              : DETR decoder + DN-DETR denoising
  - FlorencePhase1Model      : Florence-2 backbone wrapper
  - freeze_base / unfreeze_bart helpers
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_convert, generalized_box_iou


# ── Box conversion utilities ──────────────────────────────────────────────

def generalized_box_iou_xyxy(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    return generalized_box_iou(b1, b2)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    return box_convert(boxes, "cxcywh", "xyxy")


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    return box_convert(boxes, "xyxy", "cxcywh")


# ── Focal Loss ─────────────────────────────────────────────────────────────

def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_boxes: int,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Sigmoid focal loss for DETR classification (handles fg/bg imbalance).

    Args:
        inputs:  (N, C) raw logits (before sigmoid)
        targets: (N, C) one-hot targets

    Note:
        alpha=0.75 (not 0.25) because with class-agnostic 2-class setup
        and 100 queries vs ~5-10 GT boxes, foreground is rare and needs
        higher weight to avoid bg-dominated gradients.
    """
    prob = inputs.sigmoid()
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (loss * alpha_t).sum() / max(num_boxes, 1)


# ── Positional Embedding ──────────────────────────────────────────────────

class PositionEmbeddingSine2D(nn.Module):
    def __init__(self, num_pos_feats: int = 128, temperature: int = 10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        h = w = int(math.sqrt(seq_len))
        if h * w != seq_len:
            for hh in range(h + 2, h - 3, -1):
                if hh > 0 and seq_len % hh == 0:
                    h = hh
                    w = seq_len // hh
                    break
            else:
                h = w = int(math.ceil(math.sqrt(seq_len)))

        y_embed = torch.arange(1, h + 1, dtype=torch.float32, device=x.device)
        x_embed = torch.arange(1, w + 1, dtype=torch.float32, device=x.device)
        y_embed = y_embed.unsqueeze(1).repeat(1, w)
        x_embed = x_embed.unsqueeze(0).repeat(h, 1)
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (
            2 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats
        )
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3
        ).flatten(2)
        pos_y = torch.stack(
            (pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3
        ).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2).view(1, h * w, self.num_pos_feats * 2)
        if pos.size(1) > seq_len:
            pos = pos[:, :seq_len, :]
        elif pos.size(1) < seq_len:
            pad = pos[:, -1:, :].expand(1, seq_len - pos.size(1), -1)
            pos = torch.cat([pos, pad], dim=1)
        return pos.detach()


# ── DETR NAR Head with DN-DETR ────────────────────────────────────────────

class DetrNarHead(nn.Module):
    """DETR NAR head with DN-DETR denoising queries for faster convergence.

    During training, GT boxes + noise are used as extra "denoising queries"
    with direct supervision (no Hungarian matching needed). This provides
    stable gradient signal and speeds up convergence 5-10x.
    """

    def __init__(
        self,
        dim: int,
        num_queries: int,
        num_classes: int,
        num_layers: int,
        dropout: float,
        dn_number: int = 5,
        dn_noise_scale: float = 0.4,
        dn_label_noise: float = 0.2,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.dim = dim

        # Learnable matching queries
        self.query_embed = nn.Embedding(num_queries, dim)

        # Transformer decoder
        layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=8,
            dim_feedforward=dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

        # Prediction heads (shared between matching and denoising)
        self.class_head = nn.Linear(dim, num_classes)
        self.bbox_head = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, 4),
        )
        # Init bbox bias: sigmoid(0.0) = 0.5 → initial prediction is
        # centered box at (0.5, 0.5) with size (0.5, 0.5) = half image.
        # This avoids the gradient conflict from the old bias[-1.386] trick
        # which forced w,h ≈ 0.2 and created unstable early-stage matching.
        nn.init.constant_(self.bbox_head[-1].bias, 0.0)

        # DN-DETR components
        self.dn_number = dn_number
        self.dn_noise_scale = dn_noise_scale
        self.dn_label_noise = dn_label_noise
        self.dn_query_proj = nn.Sequential(nn.Linear(4, dim), nn.LayerNorm(dim))
        self.label_enc = nn.Embedding(num_classes, dim)

    def forward(
        self,
        memory: torch.Tensor,
        gt_boxes_xyxy: Optional[torch.Tensor] = None,
        gt_cls: Optional[torch.Tensor] = None,
        training: bool = False,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ):
        b = memory.size(0)
        match_q = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)

        if training and gt_boxes_xyxy is not None:
            dn_q, dn_targets, attn_mask = self._prepare_dn(
                gt_boxes_xyxy, gt_cls, b, memory.device
            )
            if dn_q is not None:
                all_q = torch.cat([match_q, dn_q], dim=1)
                hs = self.decoder(
                    tgt=all_q,
                    memory=memory,
                    tgt_mask=attn_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                )
                match_hs = hs[:, : self.num_queries]
                dn_hs = hs[:, self.num_queries :]
                logits_m = self.class_head(match_hs)
                boxes_m = torch.sigmoid(self.bbox_head(match_hs))
                logits_dn = self.class_head(dn_hs)
                boxes_dn = torch.sigmoid(self.bbox_head(dn_hs))
                loss_dn = self._dn_loss(logits_dn, boxes_dn, dn_targets)
                return logits_m, boxes_m, loss_dn

        # No denoising (inference or no GT)
        hs = self.decoder(
            tgt=match_q,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        logits = self.class_head(hs)
        boxes = torch.sigmoid(self.bbox_head(hs))
        if training:
            return logits, boxes, torch.tensor(0.0, device=memory.device)
        return logits, boxes

    def _prepare_dn(self, gt_boxes_xyxy, gt_cls, bsz, device):
        """Prepare denoising queries from GT boxes + noise."""
        valid_counts = [int((gt_cls[i] >= 0).sum().item()) for i in range(bsz)]
        max_g = max(valid_counts) if valid_counts else 0
        if max_g == 0:
            return None, None, None

        num_dn = max_g * self.dn_number
        dn_queries = torch.zeros(bsz, num_dn, self.dim, device=device)
        tgt_boxes_cxcywh = torch.zeros(bsz, num_dn, 4, device=device)
        tgt_boxes_xyxy = torch.zeros(bsz, num_dn, 4, device=device)
        tgt_cls = torch.full((bsz, num_dn), -1, dtype=torch.long, device=device)
        tgt_valid = torch.zeros(bsz, num_dn, dtype=torch.bool, device=device)

        for i in range(bsz):
            g = valid_counts[i]
            if g == 0:
                continue
            boxes_xyxy = gt_boxes_xyxy[i, :g]
            boxes_cxcywh = box_xyxy_to_cxcywh(boxes_xyxy)
            cls = gt_cls[i, :g]

            for grp in range(self.dn_number):
                start = grp * max_g
                noise = torch.randn(g, 4, device=device) * self.dn_noise_scale
                noise[:, :2] *= boxes_cxcywh[:, 2:].clamp(min=0.01)
                noisy = (boxes_cxcywh + noise).clamp(0.0, 1.0)

                noisy_cls = cls.clone()
                if self.dn_label_noise > 0:
                    flip = torch.rand(g, device=device) < self.dn_label_noise
                    rand_cls = torch.randint(0, self.num_classes, (g,), device=device)
                    noisy_cls[flip] = rand_cls[flip]

                q = self.dn_query_proj(noisy) + self.label_enc(
                    noisy_cls.clamp(0, self.num_classes - 1)
                )
                dn_queries[i, start : start + g] = q
                tgt_boxes_cxcywh[i, start : start + g] = boxes_cxcywh
                tgt_boxes_xyxy[i, start : start + g] = boxes_xyxy
                tgt_cls[i, start : start + g] = cls
                tgt_valid[i, start : start + g] = True

        dn_targets = {
            "boxes_cxcywh": tgt_boxes_cxcywh,
            "boxes_xyxy": tgt_boxes_xyxy,
            "classes": tgt_cls,
            "valid": tgt_valid,
        }

        n_match = self.num_queries
        n_total = n_match + num_dn
        attn_mask = torch.zeros(n_total, n_total, device=device, dtype=torch.bool)
        attn_mask[:n_match, n_match:] = True   # matching cannot see denoising
        attn_mask[n_match:, :n_match] = True   # denoising cannot see matching

        return dn_queries, dn_targets, attn_mask

    def _dn_loss(self, logits_dn, boxes_dn, dn_targets):
        """Compute denoising loss: direct supervision without Hungarian matching."""
        valid = dn_targets["valid"]
        if not valid.any():
            return torch.tensor(0.0, device=logits_dn.device)

        pred_logits = logits_dn[valid]
        pred_boxes = boxes_dn[valid]
        gt_cxcywh = dn_targets["boxes_cxcywh"][valid]
        gt_xyxy = dn_targets["boxes_xyxy"][valid]
        gt_cls = dn_targets["classes"][valid]
        n = pred_logits.size(0)

        target_onehot = torch.zeros_like(pred_logits)
        target_onehot[
            torch.arange(n, device=pred_logits.device),
            gt_cls.clamp(0, self.num_classes - 1),
        ] = 1.0
        loss_cls = sigmoid_focal_loss(pred_logits, target_onehot, num_boxes=n)

        loss_l1 = F.l1_loss(pred_boxes, gt_cxcywh, reduction="mean")

        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        giou_matrix = generalized_box_iou_xyxy(pred_xyxy, gt_xyxy)
        loss_giou = (1.0 - torch.diag(giou_matrix)).mean()

        return 2.0 * loss_cls + 5.0 * loss_l1 + 2.0 * loss_giou


# ── Florence Phase-1 Wrapper ─────────────────────────────────────────────

class FlorencePhase1Model(nn.Module):
    """Linear Proj + DETR NAR (with DN-DETR) + BART adapter. DaViT+BART frozen."""

    def __init__(self, florence, cfg, num_image_tokens, text_hidden):
        super().__init__()
        self.florence = florence
        self.cfg = cfg
        self.num_image_tokens = num_image_tokens

        vc = florence.config.vision_config
        if hasattr(vc, "dim_embed"):
            self.dv = vc.dim_embed[-1]
        elif hasattr(vc, "embed_dim"):
            self.dv = vc.embed_dim if isinstance(vc.embed_dim, int) else vc.embed_dim[-1]
        else:
            self.dv = vc.projection_dim

        d = cfg["DETR_DIM"]
        self.linear_proj = nn.Sequential(nn.Linear(self.dv, d), nn.LayerNorm(d))
        self.bart_adapter = nn.Sequential(nn.Linear(d, text_hidden), nn.LayerNorm(text_hidden))
        self.detr = DetrNarHead(
            dim=d,
            num_queries=cfg["NUM_QUERIES"],
            num_classes=cfg["NUM_CLASSES"],
            num_layers=cfg["NUM_DETR_LAYERS"],
            dropout=cfg["DETR_DROPOUT"],
            dn_number=cfg.get("DN_NUMBER", 5),
            dn_noise_scale=cfg.get("DN_NOISE_SCALE", 0.4),
            dn_label_noise=cfg.get("DN_LABEL_NOISE", 0.2),
        )
        self._num_classes = cfg["NUM_CLASSES"]
        self.pos_embed_generator = PositionEmbeddingSine2D(num_pos_feats=d // 2)
        self._init_proj()

    def _init_proj(self):
        for m in self.linear_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_image_tokens(self, pixel_values, compute_bart=False):
        vt = self.florence.vision_tower.forward_features_unpool(pixel_values)
        v_tokens = self.linear_proj(vt) + self.pos_embed_generator(vt)
        if compute_bart:
            pooled = F.adaptive_avg_pool1d(
                vt.transpose(1, 2), self.num_image_tokens
            ).transpose(1, 2)
            bart_feats = self.bart_adapter(self.linear_proj(pooled))
        else:
            bart_feats = None
        return v_tokens, bart_feats

    def forward_caption(self, input_ids, attention_mask, pixel_values, labels):
        out = self.florence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
        )
        return out.loss

    def forward_ground(self, pixel_values, gt_boxes, gt_cls, training=True):
        v_tokens, _ = self.encode_image_tokens(pixel_values, compute_bart=False)
        if training:
            logits, pred_cxcywh, loss_dn = self.detr(
                v_tokens, gt_boxes_xyxy=gt_boxes, gt_cls=gt_cls, training=True
            )
        else:
            logits, pred_cxcywh = self.detr(v_tokens, training=False)
            loss_dn = torch.tensor(0.0, device=pixel_values.device)
        loss_match = self._hungarian_loss(logits, pred_cxcywh, gt_boxes, gt_cls)
        lambda_dn = self.cfg.get("LAMBDA_DN", 1.0)
        return loss_match + lambda_dn * loss_dn

    def forward(self, pixel_values, input_ids, attention_mask, labels, gt_boxes, gt_cls):
        """Unified forward for DataParallel -- returns (loss_cap, loss_det)."""
        is_trainable = any(p.requires_grad for p in self.florence.parameters())
        if is_trainable:
            loss_cap = self.forward_caption(input_ids, attention_mask, pixel_values, labels)
        else:
            loss_cap = torch.tensor(0.0, device=pixel_values.device)
        loss_det = self.forward_ground(pixel_values, gt_boxes, gt_cls, training=self.training)
        return loss_cap.unsqueeze(0), loss_det.unsqueeze(0)

    def predict_boxes(self, pixel_values):
        """Inference: return (class_logits, pred_xyxy)."""
        v_tokens, _ = self.encode_image_tokens(pixel_values, compute_bart=False)
        logits, pred_cxcywh = self.detr(v_tokens, training=False)
        pred_xyxy = box_cxcywh_to_xyxy(pred_cxcywh)
        return logits, pred_xyxy

    def _hungarian_loss(self, logits, pred_cxcywh, gt_boxes, gt_cls):
        """Hungarian matching: Cost = 2*cls + 5*L1(cxcywh) + 2*GIoU(xyxy).

        Uses sigmoid-based focal cost (consistent with Focal Loss classification).
        """
        bsz, num_q, num_c = logits.shape
        losses = []
        for i in range(bsz):
            valid = gt_cls[i] >= 0
            g = int(valid.sum().item())
            if g == 0:
                continue
            p_logits = logits[i]
            p_cxcywh = pred_cxcywh[i]
            p_xyxy = box_cxcywh_to_xyxy(p_cxcywh)
            g_boxes_xyxy = gt_boxes[i, :g]
            g_boxes_cxcywh = box_xyxy_to_cxcywh(g_boxes_xyxy)
            g_cls_i = gt_cls[i, :g]

            with torch.no_grad():
                # Sigmoid-based focal cost per GT class (alpha=0.75 consistent with loss)
                prob = p_logits.sigmoid()  # (num_q, num_c)
                # Build cost matrix: for each query-GT pair, compute focal cost
                # at the GT's class column
                neg_cost_cls = -(1 - prob + 1e-8).log() * (1 - 0.75) * prob ** 2
                pos_cost_cls = -(prob + 1e-8).log() * 0.75 * (1 - prob) ** 2
                # For each GT j with class c_j, cost = pos_cost[:, c_j] - neg_cost[:, c_j]
                gt_cls_clamped = g_cls_i.long().clamp(0, num_c - 1)  # (g,)
                # Gather per-GT-class columns: (num_q, g)
                cost_cls = (
                    pos_cost_cls[:, gt_cls_clamped] - neg_cost_cls[:, gt_cls_clamped]
                )
                cost_l1 = torch.cdist(p_cxcywh.detach(), g_boxes_cxcywh, p=1)
                cost_giou = -generalized_box_iou_xyxy(p_xyxy.detach(), g_boxes_xyxy)
                C = 2.0 * cost_cls + 5.0 * cost_l1 + 2.0 * cost_giou
                row_idx, col_idx = linear_sum_assignment(C.cpu().numpy())

            row = torch.as_tensor(row_idx, device=logits.device, dtype=torch.long)
            col = torch.as_tensor(col_idx, device=logits.device, dtype=torch.long)

            target_onehot = torch.zeros_like(p_logits)
            target_onehot[row, g_cls_i[col].long().clamp(0, num_c - 1)] = 1.0
            loss_ce = sigmoid_focal_loss(p_logits, target_onehot, num_boxes=g)

            loss_l1 = F.l1_loss(p_cxcywh[row], g_boxes_cxcywh[col], reduction="mean")

            matched_giou = generalized_box_iou_xyxy(p_xyxy[row], g_boxes_xyxy[col])
            loss_giou = (1.0 - torch.diag(matched_giou)).mean()

            losses.append(2.0 * loss_ce + 5.0 * loss_l1 + 2.0 * loss_giou)

        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()


# ── Freeze / Unfreeze helpers ─────────────────────────────────────────────

def freeze_base(model: FlorencePhase1Model):
    """Phase 1: freeze ALL of florence (DaViT + BART).
    Only train: linear_proj, pos_embed, detr (including DN components).
    """
    for p in model.florence.parameters():
        p.requires_grad = False
    for p in model.linear_proj.parameters():
        p.requires_grad = True
    for p in model.bart_adapter.parameters():
        p.requires_grad = False
    for p in model.detr.parameters():
        p.requires_grad = True


def unfreeze_bart(model: FlorencePhase1Model):
    """Phase 2: enable BART adapter + BART decoder for captioning."""
    for p in model.florence.language_model.parameters():
        p.requires_grad = True
    for p in model.bart_adapter.parameters():
        p.requires_grad = True
