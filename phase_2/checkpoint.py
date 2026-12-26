"""Florence-2 DETR NAR — Checkpoint Manager (Standalone)"""
from pathlib import Path
import torch


class CheckpointManager:
    def __init__(self, output_dir, name="checkpoint", keep_top_k=3):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.keep_top_k = keep_top_k

    def _build_payload(self, epoch, global_step, model_sd, optim_sd, sched_sd, scaler_sd, cfg, extra=None):
        payload = {
            "epoch": epoch, "global_step": global_step,
            "model_state_dict": model_sd, "optimizer_state_dict": optim_sd,
            "scheduler_state_dict": sched_sd, "scaler_state_dict": scaler_sd,
            "cfg": {k: str(v) if not isinstance(v, (int, float, bool, str, type(None), list, dict)) else v
                    for k, v in cfg.items()},
        }
        if extra:
            payload["extra"] = extra
        return payload

    def save(self, epoch, global_step, model_sd, optim_sd, sched_sd, scaler_sd, cfg, extra=None):
        """Save a regular epoch checkpoint (subject to keep_top_k cleanup)."""
        payload = self._build_payload(epoch, global_step, model_sd, optim_sd, sched_sd, scaler_sd, cfg, extra)
        fname = f"{self.name}_ep{epoch:03d}_step{global_step}.pt"
        path = self.output_dir / fname
        torch.save(payload, path)
        self._cleanup()
        return str(path)

    def save_best(self, epoch, global_step, model_sd, optim_sd, sched_sd, scaler_sd, cfg,
                  best_name="best_phase2.pth", extra=None):
        """Save the best checkpoint by mAP — NEVER deleted by keep_top_k cleanup.

        Always overwrites the same file so there is exactly one 'best' checkpoint.
        `extra` should include at least {'best_map': float, 'epoch': int}.
        """
        payload = self._build_payload(epoch, global_step, model_sd, optim_sd, sched_sd, scaler_sd, cfg, extra)
        path = self.output_dir / best_name
        torch.save(payload, path)
        return str(path)

    def _cleanup(self):
        pts = sorted(self.output_dir.glob(f"{self.name}_*.pt"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
        for p in pts[self.keep_top_k:]:
            p.unlink(missing_ok=True)

    def load(self, path, map_location="cpu"):
        return torch.load(path, map_location=map_location, weights_only=False)
