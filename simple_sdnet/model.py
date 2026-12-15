"""Minimal 2D SDNet: segmentation path only, no reconstruction head.

Stripped down from an SDNet implementation (SDNet2D with its layer engine): no reconstruction branch,
no fluid / anatomy head, no boundary-existence head, 2D only.

Pipeline (per B-scan, image (B, 1, H, W)):
    U-Net (smp, efficientnet encoder)    -> features      (B, 64, H, W)
    LayerPredictor                       -> logits        (B, L, H, W)   L = n_boundaries
    softmax over H                       -> bnd_probs     (B, L, H, W)
    soft-argmax over H                   -> positions     (B, L, W)
    topological ordering (relu chain)    -> positions     (B, L, W)      monotone top->bottom
    sigmoid cumulative masks + diff      -> layer_masks   (B, L+1, H, W) soft, ~one-hot

Conditioning (the dataset-ID model: one-hot dataset ID as input): with
cond_dim > 0, a conditioning vector c (B, cond_dim) is mapped by an MLP to FiLM parameters
(gamma, beta) for every U-Net DECODER block output, the U-Net output features and the output of the
head's first block: x -> x * (1 + gamma) + beta, per channel. The encoder is not conditioned. The last
MLP layer starts at zero, so an untrained conditioning is the identity. Forward hooks keep the
parameter names of the unconditioned model.

Supervised losses (same as the SDNet trainer's src terms, simplified):
    Huber(delta=0.5) on boundary positions, multi-class Dice on layer_masks,
    std penalty on the depth distributions, continuity penalty.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class FactorizedConvBlock2D(nn.Module):
    """Residual block of (k x 3) then (3 x k) convs. Copy of common.conv_block_2d_factorized."""

    def __init__(self, ch_in, ch_out, kernel_size=11, drop_rate=0.0):
        super().__init__()
        k = kernel_size // 2

        def fact_conv(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=(kernel_size, 3), padding=(k, 1)),
                nn.Conv2d(cout, cout, kernel_size=(3, kernel_size), padding=(1, k)),
                nn.InstanceNorm2d(cout, affine=True),
                nn.Dropout2d(drop_rate),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.init_conv = fact_conv(ch_in, ch_out)
        self.conv = nn.Sequential(fact_conv(ch_out, ch_out), fact_conv(ch_out, ch_out))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        init = self.init_conv(x)
        return self.act(self.conv(init) + init)


class LayerPredictor(nn.Module):
    """Boundary head: features -> one depth-logit map per boundary. Copy of components.LayerPredictor (2D)."""

    def __init__(self, n_boundaries, ch_in=64, ch_out=32, kernel_size=11, drop_rate=0.0):
        super().__init__()
        self.model = nn.Sequential(
            FactorizedConvBlock2D(ch_in, ch_out, kernel_size=kernel_size, drop_rate=drop_rate),
            nn.Conv2d(ch_out, ch_out, kernel_size=5, dilation=2, padding=4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.InstanceNorm2d(ch_out, affine=True),
            nn.Conv2d(ch_out, n_boundaries, kernel_size=1),
        )

    def forward(self, x, film=None):
        if film is None:
            return self.model(x)
        return self.model[1:](film(self.model[0](x)))


class FiLMGenerator(nn.Module):
    """c (B, cond_dim) -> list of (gamma, beta), each (B, C_i, 1, 1), for the given channel counts."""

    def __init__(self, cond_dim, channels, hidden=128):
        super().__init__()
        self.channels = list(channels)
        self.mlp = nn.Sequential(nn.Linear(cond_dim, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, hidden),
                                 nn.LeakyReLU(0.2), nn.Linear(hidden, 2 * sum(self.channels)))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, c):
        p = self.mlp(c.float())
        out, k = [], 0
        for ch in self.channels:
            g, b = p[:, k:k + ch], p[:, k + ch:k + 2 * ch]
            out.append((g[:, :, None, None], b[:, :, None, None]))
            k += 2 * ch
        return out


def _film(x, gb):
    g, b = gb
    return x * (1 + g.to(x.dtype)) + b.to(x.dtype)


DECODER_CHANNELS = (256, 128, 64, 32, 16)     # smp Unet default (build_unet does not change it)
# FiLM sites, in the generator's parameter order: the five decoder blocks, the U-Net output (feat_channels, input
# of the head) and the head (after its first conv block). film_sites restricts conditioning to a subset;
# None = all seven (the paper's ID model).
FILM_SITES = tuple(f"dec{i}" for i in range(len(DECODER_CHANNELS))) + ("unet_out", "head")


def build_unet(out_channels=64, backbone="efficientnet-b5", encoder_weights="imagenet", in_channels=1):
    """Same backbone as configs/networks/encoder_decoder/efficient_net.yaml."""
    from segmentation_models_pytorch import Unet
    kw = dict(encoder_name=backbone, encoder_weights=encoder_weights,
              in_channels=in_channels, classes=out_channels)
    try:  # smp >= 0.5 (what SDNet uses)
        return Unet(**kw, decoder_use_norm={"type": "instancenorm", "affine": True},
                    decoder_interpolation="bilinear")
    except TypeError:
        import warnings
        warnings.warn("old segmentation_models_pytorch: falling back to BatchNorm decoder with "
                      "nearest upsampling (SDNet uses InstanceNorm + bilinear, smp>=0.5).")
        return Unet(**kw, decoder_use_batchnorm=True)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SimpleSDNet(nn.Module):
    def __init__(self, n_classes=10, backbone="efficientnet-b5", encoder_weights="imagenet",
                 feat_channels=64, head_channels=32, head_kernel_size=11, mask_slope=5.0, cond_dim=0,
                 film_hidden=128, film_sites=None):
        """
        Args:
            n_classes: number of layer classes incl. background above and below the retina
                       (n_boundaries = n_classes - 1). SDNet default: 10.
            mask_slope: steepness of the sigmoid that renders positions into layer masks.
        """
        super().__init__()
        self.n_classes = n_classes
        self.n_boundaries = n_classes - 1
        self.mask_slope = mask_slope
        self.u_net = build_unet(feat_channels, backbone, encoder_weights)
        self.layer_predictor = LayerPredictor(self.n_boundaries, feat_channels, head_channels, head_kernel_size)
        self.cond_dim = int(cond_dim)
        self._film_params = None
        sites = list(FILM_SITES) if film_sites in (None, "all") else list(film_sites)
        unknown = sorted(set(sites) - set(FILM_SITES))
        assert not unknown and sites, f"film_sites must be a non-empty subset of {FILM_SITES}: {film_sites}"
        self.film_sites = [s for s in FILM_SITES if s in sites]            # canonical order
        self._site = {s: k for k, s in enumerate(self.film_sites)}         # site -> index into the generator output
        if self.cond_dim > 0:
            blocks = self.u_net.decoder.blocks
            assert len(blocks) == len(DECODER_CHANNELS), len(blocks)
            ch = dict(zip(FILM_SITES, list(DECODER_CHANNELS) + [feat_channels, head_channels]))
            self.film = FiLMGenerator(self.cond_dim, [ch[s] for s in self.film_sites], film_hidden)
            for i, blk in enumerate(blocks):
                if f"dec{i}" in self._site:
                    blk.register_forward_hook(self._decoder_hook(self._site[f"dec{i}"]))

    def _decoder_hook(self, i):
        def hook(module, inputs, output):
            if self._film_params is None:
                return None
            gb = self._film_params[i]
            assert output.shape[1] == gb[0].shape[1], (i, output.shape, gb[0].shape)
            return _film(output, gb)
        return hook

    # -- layer engine (LayerEngine2D_SCN) ------------------------------------
    @staticmethod
    def soft_argmax(bnd_probs):
        """(B, L, H, W) -> (B, L, W): expected row index under the per-column depth distribution."""
        H = bnd_probs.shape[2]
        rows = torch.arange(H, device=bnd_probs.device, dtype=bnd_probs.dtype).view(1, 1, H, 1)
        return (bnd_probs * rows).sum(dim=2)

    @staticmethod
    def depth_std(bnd_probs, positions):
        """Std of each depth distribution, normalised by H (same units as the SDNet w_std term)."""
        H = bnd_probs.shape[2]
        rows = torch.arange(H, device=bnd_probs.device, dtype=bnd_probs.dtype).view(1, 1, H, 1)
        var = (bnd_probs * ((rows - positions.unsqueeze(2)) / H) ** 2).sum(dim=2)
        return torch.sqrt(var + 1e-12)

    def enforce_order(self, positions):
        """Make boundaries monotone (top -> bottom). During training randomly anchor at the top or
        the bottom so neither direction is biased; at eval always anchor at the bottom."""
        new = positions.clone()
        L = positions.shape[1]
        if self.training and np.random.rand() < 0.5:
            for i in range(1, L):  # anchored at top: push lower boundaries down
                new[:, i] = new[:, i - 1] + F.relu(new[:, i] - positions[:, i - 1])
        else:
            for i in range(L - 2, -1, -1):  # anchored at bottom: push upper boundaries up
                new[:, i] = new[:, i + 1] - F.relu(positions[:, i + 1] - new[:, i])
        return new

    def positions_to_masks(self, positions, H):
        """(B, L, W) boundary positions -> (B, L+1, H, W) soft layer masks (class 0 = above first boundary)."""
        rows = torch.arange(H, device=positions.device, dtype=positions.dtype).view(1, 1, H, 1)
        below = torch.sigmoid((rows - positions.unsqueeze(2) + 0.5) * self.mask_slope)  # 1 below boundary l
        cum = torch.cat([torch.ones_like(below[:, :1]), below], dim=1)                # (B, L+1, H, W)
        masks = cum.clone()
        masks[:, :-1] = cum[:, :-1] - cum[:, 1:]  # between boundary l-1 and l
        return masks

    # -- forward -------------------------------------------------------------
    def forward(self, img, cond=None):
        """
        Args:
            img: (B, 1, H, W), H and W divisible by 32.
            cond: (B, cond_dim) conditioning vector (required iff cond_dim > 0).
        Returns dict:
            logits      (B, L, H, W)   raw depth logits
            bnd_probs   (B, L, H, W)   softmax over H
            positions   (B, L, W)      ordered boundary rows (float, clamped to [0, H-1])
            raw_positions (B, L, W)    soft-argmax before ordering
            layer_masks (B, L+1, H, W) soft layer segmentation
        """
        H = img.shape[2]
        if self.cond_dim > 0:
            assert cond is not None and cond.shape[-1] == self.cond_dim, "conditioned model needs cond (B, cond_dim)"
            self._film_params = self.film(cond)
            try:
                features = self.u_net(img)
                if "unet_out" in self._site:
                    features = _film(features, self._film_params[self._site["unet_out"]])
            finally:
                params, self._film_params = self._film_params, None
            head_film = ((lambda x: _film(x, params[self._site["head"]])) if "head" in self._site   # noqa: E731
                         else None)
        else:
            assert cond is None, "cond given to an unconditioned model"
            features, head_film = self.u_net(img), None
        logits = self.layer_predictor(features, head_film).float()
        bnd_probs = torch.softmax(logits, dim=2)
        raw_positions = self.soft_argmax(bnd_probs)
        positions = self.enforce_order(raw_positions)
        if not self.training:
            positions = positions.clamp(0, H - 1)
        layer_masks = self.positions_to_masks(positions, H)
        return dict(logits=logits, bnd_probs=bnd_probs, positions=positions,
                    raw_positions=raw_positions, layer_masks=layer_masks)

    @torch.no_grad()
    def predict(self, img, cond=None):
        """Convenience: (positions (B, L, W), hard label map (B, H, W))."""
        was_training = self.training
        self.eval()
        out = self(img, cond)
        self.train(was_training)
        return out["positions"], out["layer_masks"].argmax(dim=1)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def dice_loss(pred, target, n_classes, ignore_index=255):
    """Batch-aggregated multi-class Dice, background (class 0) excluded. pred (B, C, H, W), target (B, H, W)."""
    valid = (target != ignore_index).unsqueeze(1).float()
    target = torch.where(target == ignore_index, torch.zeros_like(target), target).long()
    onehot = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float() * valid
    pred = pred * valid
    inter = (pred * onehot).sum(dim=(0, 2, 3))
    union = pred.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    dice = (2 * inter + 1e-6) / (union + 1e-6)
    return (1 - dice[1:]).mean()


def boundary_nll(logits, gt_positions, valid, reduction="mean", return_kl=False):
    """Soft-target cross-entropy of the boundary label under each column's depth distribution.

    For every (b, l, w), p = softmax(logits[b, l, :, w]) is a distribution over the H rows.
    Row r is the centre of pixel r, counting from 0 (the convention of soft_argmax).

    Target: a sub-pixel label y in [0, H-1] is split linearly between its two neighbouring rows,
        r0 = min(floor(y), H - 2),   f = y - r0,
        q[r0] = 1 - f,   q[r0 + 1] = f.
    Then E_q[r] = y exactly and Var_q[r] = f(1 - f) <= 0.25 px^2 (std <= 0.5 px): the narrowest
    distribution on the integer rows whose mean is y. No Gaussian smoothing. In the spread measure
    of variance_estimation_v1/boundary_variance.py, S = 0.5 E|r - r'| = sum_r F(1 - F), the target
    has S = f(1 - f) <= 0.25 px.

    Loss per entry:
        l = -(1 - f) log p[r0] - f log p[r0 + 1] = H(q) + KL(q || p).
    Its minimum is at p = q, where l = H(q), between 0 (f = 0) and ln 2 (f = 0.5): the raw value is
    not 0 at a perfect fit and depends on where labels fall on the pixel grid. return_kl also gives
    the KL (same gradients) for logging. In expectation over the labels of an image, the optimum is
    p(r | x) = E[q | x]: the predicted width is the label variability given the image (annotator /
    injected variation, plus the grid floor above), not a separate model uncertainty.
    The gradient w.r.t. the logits is p - q: misplaced mass is pushed down by its probability,
    however far it is from y; the loss does not measure distance.

    l is an upper bound on -log p~(y) of the density p~ obtained by linear interpolation of p
    between row centres (Jensen), so it can serve as the reconstruction term of an ELBO
    (probabilistic U-Net, Kohl et al. 2018; Zepf et al. 2023) with reduction="per_image".

    An entry is ignored if valid is False, the label is not finite, or it lies outside [0, H-1]
    (masked, not clamped to the edge row).

    Args:
        logits: (B, L, H, W) raw scores, softmax over H, computed in float32.
        gt_positions: (B, L, W) label rows in pixel-centre coordinates; NaN = no label.
        valid: (B, L, W) bool mask.
        reduction: "mean" = mean over the remaining entries (0 if none);
                   "per_image" = (B,) sum over boundaries x columns, in nats per image (ELBO).
        return_kl: also return KL(q || p), reduced the same way (detached, for logging).
    """
    H = logits.shape[2]
    logp = F.log_softmax(logits.float(), dim=2)
    gt = gt_positions.to(logp.dtype)
    valid = valid.bool() & torch.isfinite(gt) & (gt >= 0) & (gt <= H - 1)
    y = torch.where(valid, gt, torch.zeros_like(gt))
    f0 = y.floor().long().clamp(max=H - 2)
    w1 = y - f0.to(y.dtype)
    lp0 = logp.gather(2, f0.unsqueeze(2)).squeeze(2)
    lp1 = logp.gather(2, (f0 + 1).unsqueeze(2)).squeeze(2)
    nll = -((1 - w1) * lp0 + w1 * lp1)
    nll = torch.where(valid, nll, torch.zeros_like(nll))

    def reduce(t):
        if reduction == "per_image":
            return t.flatten(1).sum(1)
        assert reduction == "mean", reduction
        return t.sum() / valid.sum().clamp(min=1)

    if not return_kl:
        return reduce(nll)
    ent = -(torch.special.xlogy(1 - w1, 1 - w1) + torch.special.xlogy(w1, w1))     # H(q), 0 at f in {0, 1}
    kl = torch.where(valid, nll - ent, torch.zeros_like(nll)).detach()
    return reduce(nll), reduce(kl)


class SDNetLoss(nn.Module):
    def __init__(self, w_reg=1.0, w_dice=1.0, w_std=1.0, w_continuity=1.0,
                 huber_delta=0.5, max_discontinuity=1.5, std_floor=0.0, loss_type="huber"):
        """loss_type 'huber': Huber on the ordered soft-argmax positions (all runs before the bias
        injection family). 'ce': boundary_nll on the raw depth logits instead (the w_reg term)."""
        super().__init__()
        assert loss_type in ("huber", "ce"), loss_type
        self.loss_type = loss_type
        self.w_reg, self.w_dice, self.w_std, self.w_cont = w_reg, w_dice, w_std, w_continuity
        self.huber = nn.HuberLoss(delta=huber_delta, reduction="none")
        self.max_discontinuity = max_discontinuity
        self.std_floor = std_floor

    def forward(self, out, gt_positions=None, gt_seg=None):
        """
        Args:
            out: dict from SimpleSDNet.forward
            gt_positions: (B, L, W) GT boundary rows; NaN or outside (0, H) = not annotated
                          (only those columns/boundaries are skipped).
            gt_seg: (B, H, W) GT layer labels in 0..L (255 = ignore). Optional.
        """
        pos, probs = out["positions"], out["bnd_probs"]
        H = probs.shape[2]
        terms = {}
        if gt_positions is not None and self.w_reg > 0:
            valid = torch.isfinite(gt_positions) & (gt_positions > 0) & (gt_positions < H)
            gt = torch.nan_to_num(gt_positions)
            if self.loss_type == "ce":
                nll, kl = boundary_nll(out["logits"], gt_positions, valid, return_kl=True)
                terms["nll"] = self.w_reg * nll
                terms["kl_nats"] = kl            # logged only: nll minus the target entropy
            else:
                per = self.huber(pos, gt) * valid
                terms["reg"] = self.w_reg * per.sum() / valid.sum().clamp(min=1)
            terms["mae_px"] = ((pos - gt).abs() * valid).sum().detach() / valid.sum().clamp(min=1)
        if gt_seg is not None and self.w_dice > 0:
            terms["dice"] = self.w_dice * dice_loss(out["layer_masks"], gt_seg, out["layer_masks"].shape[1])
        if self.w_std > 0:
            std = SimpleSDNet.depth_std(probs, out["raw_positions"])
            terms["std"] = self.w_std * F.relu(std - self.std_floor).mean()
        if self.w_cont > 0:
            raw = out["raw_positions"]
            jumps = (raw[..., 1:] - raw[..., :-1]).abs()
            terms["cont"] = self.w_cont * F.relu(jumps - self.max_discontinuity).sum() / raw.shape[-1]
        total = sum(v for k, v in terms.items() if k not in ("mae_px", "kl_nats"))
        return total, {k: float(v) for k, v in terms.items()}


if __name__ == "__main__":
    # Smoke test on random data (no pretrained weights download).
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleSDNet(n_classes=10, backbone="efficientnet-b0", encoder_weights=None).to(dev)
    crit = SDNetLoss()
    B, H, W = 2, 256, 128
    img = torch.rand(B, 1, H, W, device=dev)
    gt_pos = torch.sort(torch.rand(B, 9, W, device=dev) * (H - 20) + 10, dim=1).values
    gt_pos[:, 3, :20] = float("nan")  # unannotated stretch
    gt_seg = model.positions_to_masks(torch.nan_to_num(gt_pos, 100.0), H).argmax(1)
    out = model(img)
    loss, parts = crit(out, gt_pos, gt_seg)
    loss.backward()
    print({k: tuple(v.shape) for k, v in out.items()})
    print("loss", float(loss), parts)
    pos, lab = model.predict(img)
    print("predict", tuple(pos.shape), tuple(lab.shape), "monotone:",
          bool((pos[:, 1:] >= pos[:, :-1] - 1e-4).all()))
