"""
Florence-2 DETR NAR Grounding Head - Checkpoint Manager
========================================================
"""
import shutil
import zipfile
from pathlib import Path

import torch


class CheckpointManager:
    def __init__(self, output_dir, name="checkpoint", keep_top_k=3):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.keep_top_k = keep_top_k

    def save(self, epoch, global_step, model_sd, optim_sd, sched_sd, scaler_sd, cfg, extra=None):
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
        self._cleanup()
        return str(path)

    def _cleanup(self):
        pts = sorted(
            self.output_dir.glob(f"{self.name}_*.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in pts[self.keep_top_k :]:
            p.unlink(missing_ok=True)

    def load(self, path, map_location="cpu"):
        return torch.load(path, map_location=map_location, weights_only=False)


def zip_checkpoint_folder(output_dir, zip_name="checkpoints"):
    """Zip all checkpoints for easy transfer."""
    out = Path(output_dir)
    zip_path = out.parent / f"{zip_name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out.rglob("*"):
            zf.write(f, f.relative_to(out.parent))
    return str(zip_path)
