import torch
import numpy as np
import os

import global_var
from trainer.lf_trainer import get_best_runner as lf_runner
from trainer.hf_trainer import get_best_runner as hf_runner
from trainer.ss2g_trainer import get_best_runner as ss2g_runner
from dataset.canonical_pose_dataset import ShapeStyleCanonPose

# Device helper — dùng GPU nếu có, ngược lại CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def to_device(tensor):
    """Chuyển tensor sang device hiện tại (CPU hoặc CUDA)."""
    return tensor.to(DEVICE)


class TailorNetModel(object):
    """Main TailorNet model class.
    This class provides API for TailorNet prediction given trained models of low
    frequency predictor, pivot high frequency predictors and ss2g predictor.
    """
    def __init__(self, lf_logdir, hf_logdir, ss2g_logdir, garment_class, gender):
        self.gender = gender
        self.garment_class = garment_class
        self.lf_logdir = lf_logdir
        self.hf_logdir = hf_logdir
        self.ss2g_logdir = ss2g_logdir
        print("USING LF LOG DIR: ", lf_logdir)
        print("USING HF LOG DIR: ", hf_logdir)
        print("USING SS2G LOG DIR: ", ss2g_logdir)

        pivots_ds = ShapeStyleCanonPose(garment_class=garment_class, gender=gender,
                                        shape_style_list_path='pivots.txt')

        # Dùng to_device thay vì .cuda() để hỗ trợ cả CPU và GPU
        self.train_betas = to_device(pivots_ds.betas)
        self.train_gammas = to_device(pivots_ds.gammas)
        self.basis = to_device(pivots_ds.unpose_v)
        self.train_pivots = pivots_ds.ss_list

        self.hf_runners = [
            hf_runner("{}/{}_{}".format(hf_logdir, shape_idx, style_idx))
            for shape_idx, style_idx in self.train_pivots
        ]
        self.lf_runner = lf_runner(lf_logdir)
        self.ss2g_runner = ss2g_runner(ss2g_logdir)

    def forward(self, thetas, betas, gammas, ret_separate=False):
        inp_type = type(thetas)
        inp_device = None if inp_type == np.ndarray else thetas.device
        bs = thetas.shape[0]

        if isinstance(thetas, np.ndarray):
            thetas = torch.from_numpy(thetas.astype(np.float32))
            betas = torch.from_numpy(betas.astype(np.float32))
            gammas = torch.from_numpy(gammas.astype(np.float32))

        # Chuyển sang đúng device
        thetas = to_device(thetas)
        betas = to_device(betas)
        gammas = to_device(gammas)

        with torch.no_grad():
            pred_disp_hf_pivot = torch.stack([
                rr.forward(thetas, betas, gammas).view(bs, -1, 3)
                for rr in self.hf_runners
            ]).transpose(0, 1)

        pred_disp_hf = self.interp4(thetas, betas, gammas, pred_disp_hf_pivot, sigma=0.01)
        pred_disp_lf = self.lf_runner.forward(thetas, betas, gammas).view(bs, -1, 3)

        if inp_type == np.ndarray:
            pred_disp_hf = pred_disp_hf.cpu().numpy()
            pred_disp_lf = pred_disp_lf.cpu().numpy()
        else:
            pred_disp_hf = pred_disp_hf.to(inp_device)
            pred_disp_lf = pred_disp_lf.to(inp_device)
        if ret_separate:
            return pred_disp_lf, pred_disp_hf
        else:
            return pred_disp_lf + pred_disp_hf

    def interp4(self, thetas, betas, gammas, pred_disp_pivot, sigma=0.5):
        """RBF interpolation with distance by SS2G."""
        # disp for given shape-style in canon pose
        bs = pred_disp_pivot.shape[0]
        rest_verts = self.ss2g_runner.forward(betas=betas, gammas=gammas).view(bs, -1, 3)
        # distance of given shape-style from pivots in terms of displacement
        # difference in canon pose
        dist = rest_verts.unsqueeze(1) - self.basis.unsqueeze(0)
        dist = (dist ** 2).sum(-1).mean(-1) * 1000.

        # compute normalized RBF distance
        weight = torch.exp(-dist/sigma)
        weight = weight / weight.sum(1, keepdim=True)

        # interpolate using weights
        pred_disp = (pred_disp_pivot * weight.unsqueeze(-1).unsqueeze(-1)).sum(1)

        return pred_disp


def _resolve_weights_dir(garment_class: str, gender: str, stage: str) -> str:
    """
    Resolve the weights directory for a given garment/gender/stage combination.

    Supports three layouts:
      Standard  : <weights_root>/<g_class>_<gender>_weights/tn_orig_<stage>/<g_class>_<gender>/
      Nested    : <weights_root>/<g_class>_<gender>_weights/<g_class>_<gender>_weights/tn_orig_<stage>/<g_class>_<gender>/
      Training  : <weights_root>/<g_class>_<gender>_weights/model_weights/tn_orig_<stage>/<g_class>_<gender>/

    The nested layout occurs when the zip archive extracted a redundant top-level
    folder (e.g. shirt_male_weights.zip → shirt_male_weights/shirt_male_weights/…).
    The training layout occurs when weights were copied directly from a training
    output directory (e.g. pant_female training → model_weights/tn_orig_lf/…).
    We detect this automatically by checking which path actually exists on disk.
    """
    key = "{}_{}" .format(garment_class, gender)
    outer = os.path.join(global_var.MODEL_WEIGHTS_PATH, "{}_weights".format(key))

    # Standard layout
    standard = os.path.join(outer, "tn_orig_{}".format(stage), key)
    if os.path.isdir(standard):
        return standard

    # Double-nested layout (zip extracted with redundant wrapper folder)
    nested = os.path.join(outer, "{}_weights".format(key), "tn_orig_{}".format(stage), key)
    if os.path.isdir(nested):
        print("  ⚠️  Detected double-nested weights for '{}': using nested path".format(key))
        return nested

    # Training output layout (model_weights/tn_orig_*/key/)
    training = os.path.join(outer, "model_weights", "tn_orig_{}".format(stage), key)
    if os.path.isdir(training):
        print("  ⚠️  Detected training-output weights for '{}': using model_weights path".format(key))
        return training

    # Fall back to standard (will raise a clear error later)
    return standard


def get_best_runner(garment_class='t-shirt', gender='female', lf_logdir=None, hf_logdir=None, ss2g_logdir=None):
    """Helper function to get TailorNet runner."""
    if lf_logdir is None:
        lf_logdir = _resolve_weights_dir(garment_class, gender, 'lf')
    else:
        lf_logdir = os.path.join(lf_logdir, "{}_{}".format(garment_class, gender))

    if hf_logdir is None:
        hf_logdir = _resolve_weights_dir(garment_class, gender, 'hf')
    else:
        hf_logdir = os.path.join(hf_logdir, "{}_{}".format(garment_class, gender))

    if ss2g_logdir is None:
        ss2g_logdir = _resolve_weights_dir(garment_class, gender, 'ss2g')
    else:
        ss2g_logdir = os.path.join(ss2g_logdir, "{}_{}".format(garment_class, gender))

    runner = TailorNetModel(lf_logdir, hf_logdir, ss2g_logdir, garment_class, gender)
    return runner


if __name__ == '__main__':
    pass