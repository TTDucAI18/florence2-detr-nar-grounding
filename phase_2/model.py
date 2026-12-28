"""
Florence-2 DETR NAR — Phase 2 Model (Standalone)
==================================================
Full architecture + Phase 2 staged-unfreeze helpers.
No dependency on Phase 1 code.
"""
import math
from typing import Optional
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_convert, generalized_box_iou


# ── Box utilities ─────────────────────────────────────────────────────────

def box_cxcywh_to_xyxy(b):
    return box_convert(b, "cxcywh", "xyxy")

def box_xyxy_to_cxcywh(b):
    return box_convert(b, "xyxy", "cxcywh")

def giou_matrix(b1, b2):
    return generalized_box_iou(b1, b2)


# ── Focal Loss ────────────────────────────────────────────────────────────

def sigmoid_focal_loss(inputs, targets, num_boxes, alpha=0.25, gamma=2.0):
    prob = inputs.sigmoid()
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (loss * alpha_t).sum() / max(num_boxes, 1)


# ── 2D Sinusoidal Positional Embedding ────────────────────────────────────

class PositionEmbeddingSine2D(nn.Module):
    def __init__(self, num_pos_feats=128, temperature=10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x):
        b, seq_len, d = x.shape
        h = w = int(math.sqrt(seq_len))
        if h * w != seq_len:
            for hh in range(h + 2, h - 3, -1):
                if hh > 0 and seq_len % hh == 0:
                    h, w = hh, seq_len // hh
                    break
            else:
                h = w = int(math.ceil(math.sqrt(seq_len)))
        y_embed = torch.arange(1, h + 1, dtype=torch.float32, device=x.device)
        x_embed = torch.arange(1, w + 1, dtype=torch.float32, device=x.device)
        y_embed = y_embed.unsqueeze(1).repeat(1, w)
        x_embed = x_embed.unsqueeze(0).repeat(h, 1)
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats)
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2).view(1, h * w, self.num_pos_feats * 2)
        if pos.size(1) > seq_len:
            pos = pos[:, :seq_len, :]
        elif pos.size(1) < seq_len:
            pad = pos[:, -1:, :].expand(1, seq_len - pos.size(1), -1)
            pos = torch.cat([pos, pad], dim=1)
        return pos.detach()


# ── DETR NAR Head with DN-DETR ────────────────────────────────────────────

class DetrNarHead(nn.Module):
    def __init__(self, dim, num_queries, num_classes, num_layers, dropout,
                 dn_number=5, dn_noise_scale=0.4, dn_label_noise=0.2,
                 cls_loss_type="focal", use_dn=True, focal_alpha: float = 0.25):
        super().__init__()
        if cls_loss_type not in ("focal", "ce"):
            raise ValueError(
                f"Unknown cls_loss_type: {cls_loss_type!r}. Expected 'focal' or 'ce'."
            )
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.dim = dim
        self.cls_loss_type = cls_loss_type
        self.use_dn = bool(use_dn)
        self.focal_alpha = float(focal_alpha)
        self.query_embed = nn.Embedding(num_queries, dim)
        layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.class_head = nn.Linear(dim, num_classes)
        self.bbox_head = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, 4),
        )
        nn.init.constant_(self.bbox_head[-1].bias, 0.0)
        self.dn_number = dn_number
        self.dn_noise_scale = dn_noise_scale
        self.dn_label_noise = dn_label_noise
        self.dn_query_proj = nn.Sequential(nn.Linear(4, dim), nn.LayerNorm(dim))
        self.label_enc = nn.Embedding(num_classes, dim)

    def forward(self, memory, gt_boxes_xyxy=None, gt_cls=None, training=False,
                memory_key_padding_mask=None):
        b = memory.size(0)
        match_q = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)
        if self.use_dn and training and gt_boxes_xyxy is not None:
            dn_q, dn_targets, attn_mask = self._prepare_dn(gt_boxes_xyxy, gt_cls, b, memory.device)
            if dn_q is not None:
                all_q = torch.cat([match_q, dn_q], dim=1)
                hs = self.decoder(tgt=all_q, memory=memory, tgt_mask=attn_mask,
                                  memory_key_padding_mask=memory_key_padding_mask)
                match_hs, dn_hs = hs[:, :self.num_queries], hs[:, self.num_queries:]
                logits_m = self.class_head(match_hs)
                boxes_m = torch.sigmoid(self.bbox_head(match_hs))
                logits_dn = self.class_head(dn_hs)
                boxes_dn = torch.sigmoid(self.bbox_head(dn_hs))
                loss_dn = self._dn_loss(logits_dn, boxes_dn, dn_targets)
                return logits_m, boxes_m, loss_dn
        hs = self.decoder(tgt=match_q, memory=memory,
                          memory_key_padding_mask=memory_key_padding_mask)
        logits = self.class_head(hs)
        boxes = torch.sigmoid(self.bbox_head(hs))
        if training:
            return logits, boxes, torch.tensor(0.0, device=memory.device)
        return logits, boxes

    def _prepare_dn(self, gt_boxes_xyxy, gt_cls, bsz, device):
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
            bx_xyxy = gt_boxes_xyxy[i, :g]
            bx_cxcywh = box_xyxy_to_cxcywh(bx_xyxy)
            cls = gt_cls[i, :g]
            for grp in range(self.dn_number):
                start = grp * max_g
                noise = torch.randn(g, 4, device=device) * self.dn_noise_scale
                noise[:, :2] *= bx_cxcywh[:, 2:].clamp(min=0.01)
                noisy = (bx_cxcywh + noise).clamp(0.0, 1.0)
                noisy_cls = cls.clone()
                if self.dn_label_noise > 0:
                    flip = torch.rand(g, device=device) < self.dn_label_noise
                    noisy_cls[flip] = torch.randint(0, self.num_classes, (g,), device=device)[flip]
                q = self.dn_query_proj(noisy) + self.label_enc(noisy_cls.clamp(0, self.num_classes - 1))
                dn_queries[i, start:start + g] = q
                tgt_boxes_cxcywh[i, start:start + g] = bx_cxcywh
                tgt_boxes_xyxy[i, start:start + g] = bx_xyxy
                tgt_cls[i, start:start + g] = cls
                tgt_valid[i, start:start + g] = True
        dn_targets = {"boxes_cxcywh": tgt_boxes_cxcywh, "boxes_xyxy": tgt_boxes_xyxy,
                       "classes": tgt_cls, "valid": tgt_valid}
        n_total = self.num_queries + num_dn
        attn_mask = torch.zeros(n_total, n_total, device=device, dtype=torch.bool)
        attn_mask[:self.num_queries, self.num_queries:] = True
        attn_mask[self.num_queries:, :self.num_queries] = True
        return dn_queries, dn_targets, attn_mask

    def _dn_loss(self, logits_dn, boxes_dn, dn_targets):
        valid = dn_targets["valid"]
        if not valid.any():
            return torch.tensor(0.0, device=logits_dn.device)
        pred_logits, pred_boxes = logits_dn[valid], boxes_dn[valid]
        gt_cxcywh, gt_xyxy = dn_targets["boxes_cxcywh"][valid], dn_targets["boxes_xyxy"][valid]
        gt_cls = dn_targets["classes"][valid]
        n = pred_logits.size(0)
        if self.cls_loss_type == "focal":
            target_oh = torch.zeros_like(pred_logits)
            target_oh[torch.arange(n, device=pred_logits.device), gt_cls.clamp(0, self.num_classes - 1)] = 1.0
            loss_cls = sigmoid_focal_loss(
                pred_logits, target_oh, num_boxes=n, alpha=self.focal_alpha
            )
        elif self.cls_loss_type == "ce":
            loss_cls = F.cross_entropy(pred_logits, gt_cls.clamp(0, self.num_classes - 1))
        else:
            raise ValueError(
                f"Unknown cls_loss_type: {self.cls_loss_type!r}. Expected 'focal' or 'ce'."
            )
        loss_l1 = F.l1_loss(pred_boxes, gt_cxcywh, reduction="mean")
        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        loss_giou = (1.0 - torch.diag(giou_matrix(pred_xyxy, gt_xyxy))).mean()
        return 2.0 * loss_cls + 5.0 * loss_l1 + 2.0 * loss_giou


# ── Florence Model Wrapper ───────────────────────────────────────────────

class FlorenceModel(nn.Module):
    """Florence-2 + Linear Proj + DETR NAR (DN-DETR) + BART adapter."""

    def __init__(self, florence, cfg, num_image_tokens, text_hidden,
                 use_pos_embed: Optional[bool] = None,
                 cls_loss_type: Optional[str] = None,
                 use_dn: Optional[bool] = None,
                 focal_alpha: Optional[float] = None):
        super().__init__()
        self.florence = florence
        self.cfg = cfg
        self.num_image_tokens = num_image_tokens
        self.train_caption = False  # Set True by staged unfreezing
        self._use_grad_ckpt = False  # Gradient checkpointing for DaViT
        self.use_pos_embed = bool(
            cfg.get("USE_POS_EMBED", True) if use_pos_embed is None else use_pos_embed
        )
        self.cls_loss_type = (
            cfg.get("CLS_LOSS_TYPE", "focal") if cls_loss_type is None else cls_loss_type
        )
        self.use_dn = bool(cfg.get("USE_DN", True) if use_dn is None else use_dn)
        self.focal_alpha = float(
            cfg.get("FOCAL_ALPHA", 0.25) if focal_alpha is None else focal_alpha
        )
        if self.cls_loss_type not in ("focal", "ce"):
            raise ValueError(
                f"Unknown cls_loss_type: {self.cls_loss_type!r}. Expected 'focal' or 'ce'."
            )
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
            dim=d, num_queries=cfg["NUM_QUERIES"], num_classes=cfg["NUM_CLASSES"],
            num_layers=cfg["NUM_DETR_LAYERS"], dropout=cfg["DETR_DROPOUT"],
            dn_number=cfg.get("DN_NUMBER", 5),
            dn_noise_scale=cfg.get("DN_NOISE_SCALE", 0.4),
            dn_label_noise=cfg.get("DN_LABEL_NOISE", 0.2),
            cls_loss_type=self.cls_loss_type,
            use_dn=self.use_dn,
            focal_alpha=self.focal_alpha,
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

    def enable_grad_checkpointing(self, enable=True, bart=False):
        """Enable gradient checkpointing for DaViT vision tower and optionally BART."""
        self._use_grad_ckpt = enable
        if enable:
            print("  [GRAD_CKPT] DaViT gradient checkpointing ENABLED")
        # BART decoder gradient checkpointing — wrap each unfrozen layer
        if bart:
            lm = self.florence.language_model
            dec_layers = None
            if hasattr(lm, 'model') and hasattr(lm.model, 'decoder'):
                dec_layers = lm.model.decoder.layers
            elif hasattr(lm, 'decoder'):
                dec_layers = lm.decoder.layers
            if dec_layers is not None:
                wrapped = 0
                for layer in dec_layers:
                    if any(p.requires_grad for p in layer.parameters()):
                        if not getattr(layer, '_ckpt_wrapped', False):
                            _orig_fwd = layer.forward
                            def _make_ckpt_fwd(orig, lyr):
                                def _ckpt_fwd(*args, **kwargs):
                                    if lyr.training:
                                        return grad_checkpoint(orig, *args, use_reentrant=False, **kwargs)
                                    return orig(*args, **kwargs)
                                return _ckpt_fwd
                            layer.forward = _make_ckpt_fwd(_orig_fwd, layer)
                            layer._ckpt_wrapped = True
                            wrapped += 1
                print(f"  [GRAD_CKPT] BART decoder: wrapped {wrapped} layers with gradient checkpointing")

    def _vision_forward(self, pixel_values):
        """DaViT forward with optional gradient checkpointing."""
        if self._use_grad_ckpt and self.training and pixel_values.requires_grad:
            # Use gradient checkpointing: recompute activations during backward
            pixel_values = pixel_values.detach().requires_grad_(True)
            vt = grad_checkpoint(
                self.florence.vision_tower.forward_features_unpool,
                pixel_values,
                use_reentrant=False,
            )
        else:
            vt = self.florence.vision_tower.forward_features_unpool(pixel_values)
        return vt

    def encode_image_tokens(self, pixel_values, compute_bart=False):
        vt = self._vision_forward(pixel_values)
        v_tokens = self.linear_proj(vt)
        if self.use_pos_embed:
            v_tokens = v_tokens + self.pos_embed_generator(vt)
        if compute_bart:
            pooled = F.adaptive_avg_pool1d(vt.transpose(1, 2), self.num_image_tokens).transpose(1, 2)
            bart_feats = self.bart_adapter(self.linear_proj(pooled))
        else:
            bart_feats = None
        return v_tokens, bart_feats

    def forward_caption(self, input_ids, attention_mask, pixel_values, labels):
        # Guard: if all labels are masked (-100), skip caption forward to avoid NaN
        valid_tokens = (labels != -100).sum()
        if valid_tokens == 0:
            return torch.tensor(0.0, device=pixel_values.device, requires_grad=False)

        out = self.florence(input_ids=input_ids, attention_mask=attention_mask,
                           pixel_values=pixel_values, labels=labels)
        if out.loss is None:
            print("[WARN] Florence forward returned loss=None! Check labels format.")
            return torch.tensor(0.0, device=pixel_values.device, requires_grad=True)
        # Guard against NaN/Inf loss (can occur with extreme BF16 values)
        if torch.isnan(out.loss) or torch.isinf(out.loss):
            print(f"[WARN] Caption loss is {out.loss.item():.4f} — skipping this batch's caption loss.")
            return torch.tensor(0.0, device=pixel_values.device, requires_grad=False)
        return out.loss

    def forward_ground(self, pixel_values, gt_boxes, gt_cls, training=True):
        v_tokens, _ = self.encode_image_tokens(pixel_values, compute_bart=False)
        if training:
            logits, pred_cxcywh, loss_dn = self.detr(
                v_tokens, gt_boxes_xyxy=gt_boxes, gt_cls=gt_cls, training=True)
        else:
            logits, pred_cxcywh = self.detr(v_tokens, training=False)
            loss_dn = torch.tensor(0.0, device=pixel_values.device)
        loss_match = self._hungarian_loss(logits, pred_cxcywh, gt_boxes, gt_cls)
        return loss_match + self.cfg.get("LAMBDA_DN", 1.0) * loss_dn

    def forward(self, pixel_values, input_ids, attention_mask, labels, gt_boxes, gt_cls):
        # Grounding first (needs full vision tower gradients)
        loss_det = self.forward_ground(pixel_values, gt_boxes, gt_cls, training=self.training)

        # Captioning: detach pixel_values so vision tower activations are NOT
        # stored a second time. Only BART decoder layers get captioning gradients.
        if self.train_caption:
            loss_cap = self.forward_caption(input_ids, attention_mask,
                                            pixel_values.detach(), labels)
        else:
            loss_cap = torch.tensor(0.0, device=pixel_values.device)
        return loss_cap.unsqueeze(0), loss_det.unsqueeze(0)

    def predict_boxes(self, pixel_values):
        v_tokens, _ = self.encode_image_tokens(pixel_values, compute_bart=False)
        logits, pred_cxcywh = self.detr(v_tokens, training=False)
        pred_xyxy = box_cxcywh_to_xyxy(pred_cxcywh)
        return logits, pred_xyxy

    def get_fg_probs(self, logits):
        """Return foreground probability (class 0) honoring cls_loss_type."""
        if self.cls_loss_type == "ce":
            return logits.softmax(dim=-1)[..., 0]
        return logits[..., 0].sigmoid()

    def _hungarian_loss(self, logits, pred_cxcywh, gt_boxes, gt_cls):
        bsz, num_q, num_c = logits.shape
        losses = []
        for i in range(bsz):
            valid = gt_cls[i] >= 0
            g = int(valid.sum().item())
            if g == 0:
                # Caption-only image (e.g. Flickr30k) — skip detection loss
                # to avoid pushing all queries to background
                continue
            p_logits, p_cxcywh = logits[i], pred_cxcywh[i]
            p_xyxy = box_cxcywh_to_xyxy(p_cxcywh)
            g_xyxy, g_cxcywh = gt_boxes[i, :g], box_xyxy_to_cxcywh(gt_boxes[i, :g])
            g_cls_i = gt_cls[i, :g]
            gc_clamp = g_cls_i.long().clamp(0, num_c - 1)
            with torch.no_grad():
                if self.cls_loss_type == "focal":
                    prob = p_logits.sigmoid()
                    # focal_alpha must match sigmoid_focal_loss(alpha=self.focal_alpha)
                    neg_cost = -(1 - prob + 1e-8).log() * (1 - self.focal_alpha) * prob ** 2
                    pos_cost = -(prob + 1e-8).log() * self.focal_alpha * (1 - prob) ** 2
                    cost_cls = pos_cost[:, gc_clamp] - neg_cost[:, gc_clamp]
                elif self.cls_loss_type == "ce":
                    prob = p_logits.softmax(dim=-1)
                    cost_cls = -prob[:, gc_clamp]
                else:
                    raise ValueError(
                        f"Unknown cls_loss_type: {self.cls_loss_type!r}. Expected 'focal' or 'ce'."
                    )
                cost_l1 = torch.cdist(p_cxcywh.detach(), g_cxcywh, p=1)
                cost_giou = -giou_matrix(p_xyxy.detach(), g_xyxy)
                C = 2.0 * cost_cls + 5.0 * cost_l1 + 2.0 * cost_giou
                row_idx, col_idx = linear_sum_assignment(C.cpu().numpy())
            row = torch.as_tensor(row_idx, device=logits.device, dtype=torch.long)
            col = torch.as_tensor(col_idx, device=logits.device, dtype=torch.long)
            if self.cls_loss_type == "focal":
                target_oh = torch.zeros_like(p_logits)
                target_oh[row, g_cls_i[col].long().clamp(0, num_c - 1)] = 1.0
                loss_ce = sigmoid_focal_loss(
                    p_logits, target_oh, num_boxes=g, alpha=self.focal_alpha
                )
            elif self.cls_loss_type == "ce":
                target_cls = torch.full(
                    (num_q,), num_c - 1, dtype=torch.long, device=logits.device
                )
                target_cls[row] = g_cls_i[col].long().clamp(0, num_c - 1)
                loss_ce = F.cross_entropy(p_logits, target_cls)
            else:
                raise ValueError(
                    f"Unknown cls_loss_type: {self.cls_loss_type!r}. Expected 'focal' or 'ce'."
                )
            loss_l1 = F.l1_loss(p_cxcywh[row], g_cxcywh[col], reduction="mean")
            loss_giou = (1.0 - torch.diag(giou_matrix(p_xyxy[row], g_xyxy[col]))).mean()
            loss_match = 2.0 * loss_ce + 5.0 * loss_l1 + 2.0 * loss_giou
            losses.append(loss_match)
        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()


# ── Phase 2 Staged Freeze / Unfreeze ─────────────────────────────────────

def apply_unfreeze_stage(model, stage_cfg, cfg, rebuild_optimizer=True):
    """
    Apply a specific unfreezing stage. Freezes everything first,
    then selectively unfreezes based on stage_cfg.

    Args:
        model: FlorenceModel (unwrapped, not DataParallel)
        stage_cfg: dict from UNFREEZE_SCHEDULE, e.g.:
            {"stage": 2, "davit_stages": 1, "bart_layers": 2,
             "lm_head": False, "caption": True}
        cfg: global CFG dict
        rebuild_optimizer: whether to rebuild optimizer (True when stage changes)

    Returns:
        optimizer if rebuild_optimizer, else None
    """
    stage = stage_cfg["stage"]
    n_dv = stage_cfg.get("davit_stages", 0)
    n_bart = stage_cfg.get("bart_layers", 0)
    unfreeze_lm_head = stage_cfg.get("lm_head", False)
    enable_caption = stage_cfg.get("caption", False)

    print(f"\n{'='*60}")
    print(f"  APPLYING UNFREEZE STAGE {stage}: {stage_cfg.get('desc', '')}")
    print(f"{'='*60}")

    # Step 1: Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # Step 2: Always unfreeze DETR + linear_proj + bart_adapter
    for p in model.detr.parameters():
        p.requires_grad = True
    for p in model.linear_proj.parameters():
        p.requires_grad = True
    for p in model.bart_adapter.parameters():
        p.requires_grad = True

    # Step 3: Conditionally unfreeze DaViT stages
    if n_dv > 0:
        vt = model.florence.vision_tower
        stages = getattr(vt, "stages", None)
        if stages is None and hasattr(vt, "model"):
            stages = getattr(vt.model, "stages", None)
        if stages is not None:
            total = len(stages)
            for i in range(max(0, total - n_dv), total):
                for p in stages[i].parameters():
                    p.requires_grad = True
            print(f"  [DaViT] Unfroze stages {max(0,total-n_dv)}-{total-1} ({n_dv}/{total})")
        else:
            all_p = list(vt.parameters())
            n_u = len(all_p) * n_dv // 4
            for p in all_p[-n_u:]:
                p.requires_grad = True
            print(f"  [DaViT] Fallback: unfroze last {n_u}/{len(all_p)} params")
        # Always unfreeze norm/proj layers if any DaViT stage is unfrozen
        for name, p in vt.named_parameters():
            if any(k in name.lower() for k in ["norm", "head", "proj"]):
                if "patch" not in name.lower():
                    p.requires_grad = True
    else:
        print(f"  [DaViT] Fully FROZEN")

    # Step 4: Conditionally unfreeze BART decoder layers
    if n_bart > 0:
        lm = model.florence.language_model
        dec_layers = None
        if hasattr(lm, "model") and hasattr(lm.model, "decoder"):
            dec_layers = lm.model.decoder.layers
        elif hasattr(lm, "decoder"):
            dec_layers = lm.decoder.layers
        if dec_layers is not None:
            total = len(dec_layers)
            for i in range(max(0, total - n_bart), total):
                for p in dec_layers[i].parameters():
                    p.requires_grad = True
            print(f"  [BART] Unfroze decoder layers {max(0,total-n_bart)}-{total-1} ({n_bart}/{total})")
            dec = lm.model.decoder if hasattr(lm, "model") else lm.decoder
            for attr in ["layernorm_embedding", "layer_norm"]:
                if hasattr(dec, attr):
                    for p in getattr(dec, attr).parameters():
                        p.requires_grad = True
    else:
        print(f"  [BART] Decoder layers fully FROZEN")

    # Step 5: Conditionally unfreeze lm_head
    if unfreeze_lm_head:
        lm = model.florence.language_model
        if hasattr(lm, "lm_head"):
            for p in lm.lm_head.parameters():
                p.requires_grad = True
            print("  [BART] Unfroze lm_head")

    # Step 6: Captioning loss toggle
    model.train_caption = enable_caption
    print(f"  [CAP] Captioning loss {'ENABLED' if enable_caption else 'DISABLED'}")

    # Summary
    _print_param_summary(model)

    if rebuild_optimizer:
        return build_phase2_optimizer(model, cfg)
    return None


def _print_param_summary(model):
    """Print trainable parameter summary."""
    groups = {"DETR": model.detr, "Linear": model.linear_proj,
              "Adapter": model.bart_adapter, "Florence": model.florence}
    total_t = total_a = 0
    print("\n  Trainable Parameters:")
    for name, mod in groups.items():
        t = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        a = sum(p.numel() for p in mod.parameters())
        total_t += t; total_a += a
        print(f"    {name:12s}: {t:>12,} / {a:>12,} ({100*t/max(a,1):.1f}%)")
    print(f"    {'TOTAL':12s}: {total_t:>12,} / {total_a:>12,} ({100*total_t/max(total_a,1):.1f}%)")


# Legacy wrapper for backward compatibility
def freeze_for_phase2(model, cfg):
    """Apply Stage 1 unfreezing (DETR + proj only). Returns optimizer."""
    from config import get_unfreeze_stage
    stage_cfg = get_unfreeze_stage(0)
    return apply_unfreeze_stage(model, stage_cfg, cfg, rebuild_optimizer=False)


def build_phase2_optimizer(model, cfg):
    """Differential LR optimizer."""
    groups = []
    detr_p = [p for p in model.detr.parameters() if p.requires_grad]
    if detr_p: groups.append({"params": detr_p, "lr": cfg["LR_DETR"], "name": "detr"})
    proj_p = [p for p in model.linear_proj.parameters() if p.requires_grad]
    if proj_p: groups.append({"params": proj_p, "lr": cfg["LR_LINEAR"], "name": "linear"})
    adap_p = [p for p in model.bart_adapter.parameters() if p.requires_grad]
    if adap_p: groups.append({"params": adap_p, "lr": cfg["LR_BART_ADAPTER"], "name": "adapter"})
    dv_p = [p for p in model.florence.vision_tower.parameters() if p.requires_grad]
    if dv_p: groups.append({"params": dv_p, "lr": cfg["LR_DAVIT"], "name": "davit"})
    bart_p = [p for p in model.florence.language_model.parameters() if p.requires_grad]
    if bart_p: groups.append({"params": bart_p, "lr": cfg["LR_BART_DEC"], "name": "bart"})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["WEIGHT_DECAY"])
    print(f"\n  Optimizer: {len(groups)} param groups")
    for pg in groups:
        n = sum(p.numel() for p in pg["params"])
        print(f"    {pg['name']:12s}: {n:>10,} params, lr={pg['lr']:.1e}")
    return opt
