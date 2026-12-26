"""
Florence-2 DETR NAR — Linear Projection Only — Checkpoint Manager
===================================================================
Manages two independent checkpoint tracks:
  1. Recent checkpoints:  keep the 3 most recent (configurable via keep_top_k)
  2. Best mAP checkpoint: a single file that is overwritten whenever mAP improves
"""
import shutil
import zipfile
from pathlib import Path

import torch


class CheckpointManager:
    """Dual-track checkpoint manager: recent + best-mAP."""

    def __init__(self, output_dir, name="checkpoint", keep_top_k=3):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.keep_top_k = keep_top_k
        self.best_map = -1.0
        self.best_map_path = self.output_dir / f"{self.name}_best_map.pt"

    def save(
        self,
        epoch,
        global_step,
        model_sd,
        optim_sd,
        sched_sd,
        scaler_sd,
        cfg,
        extra=None,
    ):
        """Save a periodic checkpoint and apply cleanup of old ones.

        Args:
            epoch:       current epoch number
            global_step: global training step
            model_sd:    model state dict
            optim_sd:    optimizer state dict
            sched_sd:    scheduler state dict
            scaler_sd:   GradScaler state dict (or None)
            cfg:         config dict
            extra:       dict of extra info (avg_loss, mAP, etc.)

        Returns:
            str: path to the saved checkpoint
        """
        payload = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model_sd,
            "optimizer_state_dict": optim_sd,
            "scheduler_state_dict": sched_sd,
            "scaler_state_dict": scaler_sd,
            "cfg": {
                k: str(v) if not isinstance(v, (int, float, bool, str, type(None), list, dict)) else v
                for k, v in cfg.items()
            },
        }
        if extra:
            payload["extra"] = extra
        fname = f"{self.name}_ep{epoch:03d}_step{global_step}.pt"
        path = self.output_dir / fname
        torch.save(payload, path)
        self._cleanup_recent()
        return str(path)

    def save_best_map(
        self,
        epoch,
        global_step,
        map_score,
        model_sd,
        optim_sd,
        sched_sd,
        scaler_sd,
        cfg,
        extra=None,
    ):
        """Save checkpoint if mAP is the best so far.

        Args:
            map_score: current mAP score (float, e.g. 25.3 for 25.3%)

        Returns:
            bool: True if this was a new best and was saved
        """
        if map_score <= self.best_map:
            return False

        self.best_map = map_score
        payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_map": map_score,
            "model_state_dict": model_sd,
            "optimizer_state_dict": optim_sd,
            "scheduler_state_dict": sched_sd,
            "scaler_state_dict": scaler_sd,
            "cfg": {
                k: str(v) if not isinstance(v, (int, float, bool, str, type(None), list, dict)) else v
                for k, v in cfg.items()
            },
        }
        if extra:
            payload["extra"] = extra

        torch.save(payload, self.best_map_path)
        print(f"  ★ New best mAP: {map_score:.2f}% — saved to {self.best_map_path}")
        return True

    def _cleanup_recent(self):
        """Keep only the most recent keep_top_k periodic checkpoints."""
        pattern = f"{self.name}_ep*_step*.pt"
        pts = sorted(
            self.output_dir.glob(pattern),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in pts[self.keep_top_k:]:
            p.unlink(missing_ok=True)

    def load(self, path, map_location="cpu"):
        """Load a checkpoint from disk."""
        return torch.load(path, map_location=map_location, weights_only=False)

    def get_best_map(self):
        """Return the current best mAP score."""
        return self.best_map

    def load_best_map_score(self):
        """Load best mAP from existing best checkpoint if it exists."""
        if self.best_map_path.is_file():
            try:
                ckpt = torch.load(self.best_map_path, map_location="cpu", weights_only=False)
                self.best_map = ckpt.get("best_map", -1.0)
                print(f"  Loaded previous best mAP: {self.best_map:.2f}%")
            except Exception as e:
                print(f"  WARNING: Could not load best mAP checkpoint: {e}")
        return self.best_map


def zip_checkpoint_folder(output_dir, zip_name="checkpoints"):
    """Zip all checkpoints for easy transfer."""
    out = Path(output_dir)
    zip_path = out.parent / f"{zip_name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out.rglob("*"):
            zf.write(f, f.relative_to(out.parent))
    return str(zip_path)
