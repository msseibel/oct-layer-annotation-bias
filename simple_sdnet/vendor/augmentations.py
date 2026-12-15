from typing import Any
import torch
from monai.transforms import RandSpatialCropd, RandCropByPosNegLabeld, CropForegroundd, RandZoomd
import numpy as np
import torch.nn as nn


class AugmentedTensorDataset(torch.utils.data.Dataset):
    def __init__(self, data, pipeline):
        self.data = data
        self.pipeline = pipeline

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        if len(item) == 2 and not isinstance(item, dict):
            item = {'img': item[0], 'gt_surface': item[1]}
        item = self.pipeline(item)
        return item


class AlignInPlaneAxesd:
    """Make the B-scan's last axis the A-scan (lateral) axis, matching gt_surface.

    OCT5k's sitk conversion is not self-consistent: 42 of its 60 volumes are stored as
    (x=lateral, y=axial) like every other `*_sitk` dataset, the other 18 as
    (x=axial, y=lateral). A static per-dataset transpose would fix one group and break
    the other, so the decision is made per sample by comparing the image width against
    the number of A-scans in gt_surface.

    Implemented as a plain callable because monai's Transposed/Lambdad return a
    MetaTensor, which the numpy-based augmentations downstream reject.
    """

    def __init__(self, keys):
        self.keys = keys

    def __call__(self, results):
        gt = results.get('gt_surface', None)
        if gt is None:
            return results
        n_ascans = gt.shape[-1]
        img = results['img']
        if img.shape[-1] == n_ascans:
            return results
        if img.shape[-2] != n_ascans:
            raise ValueError(
                f"Neither in-plane axis of the image {img.shape} matches the "
                f"{n_ascans} A-scans in gt_surface for {results.get('filename')}")
        for k in self.keys:
            if k in results:
                results[k] = np.ascontiguousarray(np.swapaxes(results[k], -1, -2))
        return results


class MapGtSegmentation(nn.Module):
    def __init__(self):
        super().__init__()
        
    def map_gt_seg(self, gt_seg, mapping):
        # gt_seg: (N, H, W)
        # mapping: dict {old_label: new_label}
        if type(gt_seg) == np.ndarray:
            # Not a good idea when gt_seg contains large values like 255.
            #lut = np.zeros(max(mapping.keys()) + 1, dtype=gt_seg.dtype)
            #for k, v in mapping.items():
            #    lut[k] = v
            #return lut[gt_seg]
            mapped_gt_seg = np.zeros_like(gt_seg)
            for old_label, new_label in mapping.items():
                mapped_gt_seg[gt_seg == old_label] = new_label
            return mapped_gt_seg
        elif type(gt_seg) == torch.Tensor:
            mapped_gt_seg = torch.zeros_like(gt_seg)
            for old_label, new_label in mapping.items():
                mapped_gt_seg[gt_seg == old_label] = new_label
            return mapped_gt_seg
        else:
            raise TypeError(f"Unsupported type {type(gt_seg)} for gt_seg in MapGtSegmentation. Expected np.ndarray or torch.Tensor.")


    def forward(self, results):
        if 'gt_semantic_seg' in results:
            # gt_mapping may be absent (dropped by a source `keys` filter) or None: the
            # annotation is then already in the target label space, so relabelling is an
            # identity no-op. Pretraining always supplies an explicit dict, so its behaviour
            # is unchanged.
            gt_seg_mapping = results.get('gt_mapping', None)
            if gt_seg_mapping is not None:
                results['gt_semantic_seg'] = self.map_gt_seg(results['gt_semantic_seg'], gt_seg_mapping)
            results.pop('gt_mapping', None)  # drop it (if present) to ease batch making
        return results
    
    def __call__(self, results):
        return self.forward(results)
class InstanceNormalization(nn.Module):
    """
    Normalizes the image based on either preloaded mean and std or computed mean and std.
    
    For preloaded mean and std, results should contain 'mean' and 'std' keys.

    You may provide mean and std during initialization. 
    The priority value determines whether to use preloaded values or use precomputed values contained in results.
    """
    def __init__(self, mean=None, std=None, priority='preloaded'):
        super().__init__()
        self.mean = mean
        self.std = std
        self.priority = priority
        
    def __call__(self, results):
        img = results['img']
        if self.priority == 'preloaded':
            if self.mean is not None and self.std is not None:
                mean = self.mean
                std = self.std
            elif 'mean' in results and 'std' in results:
                mean = results['mean']
                std = results['std']
            else:
                mean = img.mean()
                std = img.std()
        elif self.priority == 'precomputed':
            if 'mean' in results and 'std' in results:
                mean = results['mean']
                std = results['std']
            elif self.mean is not None and self.std is not None:
                mean = self.mean
                std = self.std
            else:
                mean = img.mean()
                std = img.std()
        elif self.priority == 'online':
            # Online normalization: compute mean and std from the image
            mean = img.mean()
            std = img.std()
        else:
            raise ValueError(f"Unknown priority: {self.priority}. Choose from 'preloaded', 'precomputed', or 'online'.")
        
        assert std >= 1e-4, f"Standard deviation is too small: {std} for image {results['img_meta_dict']}"
        img = (img - mean)/std
        results['img'] = img
        return results


class InstanceRescaling01():
    """ Scales the image to the range [0, 1] based on either preloaded min and max or computed min and max.
    
    Attention: This transformation may change the dtype of the image to float32.
    """
    def __init__(self, img_keys=['img'], recompute_min_max=False):
        self.img_keys = img_keys
        self.recompute_min_max = recompute_min_max

    def __call__(self, results):
        for key in self.img_keys:
            img = results[key]
            if self.recompute_min_max or 'min' not in results or 'max' not in results:
                min_val = img.min()
                max_val = img.max()
                results['min'] = min_val
                results['max'] = max_val
            else:
                min_val = results['min']
                max_val = results['max']
            img = (img - min_val) / (max_val - min_val)
            if type(img) == np.ndarray:
                results[key] = img.astype(np.float32)
            elif type(img) == torch.Tensor:
                results[key] = img.float()
        return results
    
class PadWithCoordinatesd(nn.Module):
    """Symmetric padding left-right, top-bottom, depth1-depth2"""
    def __init__(self, keys, target_size, mode='constant', value=0):
        super().__init__()
        self.keys = keys
        self.target_size = target_size
        self.mode = mode
        self.value = value

    def __call__(self, results):
        # assert 2D images for now.
        assert len(self.target_size) == 2, f"Only 2D images are supported for PadWithCoordinatesd. \
            Got target_size={self.target_size}"
        
        
        key = 'img'
        img = results[key]
        # Pad the image to the target size
        pad_left = (self.target_size[1] - img.shape[-1]) // 2
        pad_right = self.target_size[1] - img.shape[-1] - pad_left
        pad_top = (self.target_size[0] - img.shape[-2]) // 2
        pad_bottom = self.target_size[0] - img.shape[-2] - pad_top
        padding = (pad_left, pad_right, pad_top, pad_bottom)
        if (np.array(padding) <= 0).all() :
            return results
        img = torch.nn.functional.pad(
            torch.from_numpy(img), padding, mode=self.mode, value=self.value).numpy()
        results[key] = img
        
        for key in self.keys:
            if key == 'gt_semantic_seg':
                # Pad with 255 to ignore padded values
                results[key] = torch.nn.functional.pad(
                    torch.from_numpy(results[key]), padding, mode='constant', value=255).numpy()
                assert results[key].dtype == np.uint8, f"Expected gt_semantic_seg to have dtype uint8, got {results[key].dtype}"
            elif key == 'gt_surface':
                # Has shape (C, W) where C is the number of layers and W is the image width. 
                # Add pad_top to the gt_surface coordinates
                results[key] = results[key] + pad_top
                # Pad left and right with -1
                results[key] = torch.nn.functional.pad(
                    torch.from_numpy(results[key]), (pad_left, pad_right), mode='constant', value=-1).numpy()
        return results

class ResizeWithCoordinatesd(nn.Module):
    """Resize the image to target_size (H, W) and convert gt_surface coordinates.

    Coordinates follow the half-pixel-center convention used by
    F.interpolate(align_corners=False): src = (dst + 0.5) / scale - 0.5.
    gt_surface has shape (C, W): row coordinate per column, -1 = invalid.
    Resizing therefore needs two steps for gt_surface:
      1. resample the curve along the width axis (W -> target_W columns)
      2. rescale the row values to the new height
    """
    def __init__(self, keys, target_size, mode='bilinear'):
        super().__init__()
        self.keys = keys
        self.target_size = target_size
        self.mode = mode

    def _resize_array(self, arr, mode):
        t = torch.from_numpy(np.ascontiguousarray(arr))
        n_added = 4 - t.ndim
        for _ in range(n_added):
            t = t.unsqueeze(0)
        orig_dtype = t.dtype
        kwargs = {} if mode == 'nearest' else {'align_corners': False}
        t = torch.nn.functional.interpolate(
            t.float(), size=tuple(self.target_size), mode=mode, **kwargs)
        if mode == 'nearest':
            t = t.to(orig_dtype)
        for _ in range(n_added):
            t = t.squeeze(0)
        return t.numpy()

    def _resize_surface(self, surface, in_h, in_w):
        out_h, out_w = self.target_size
        scale_h = out_h / in_h
        scale_w = out_w / in_w
        # source x position (column) for each target column
        src_x = (np.arange(out_w) + 0.5) / scale_w - 0.5
        src_x = np.clip(src_x, 0, in_w - 1)
        lo = np.floor(src_x).astype(np.int64)
        hi = np.ceil(src_x).astype(np.int64)
        out = np.full((surface.shape[0], out_w), -300, dtype=np.float32)
        for c in range(surface.shape[0]):
            row = surface[c].astype(np.float64)
            valid = row >= 0
            if not valid.any():
                continue
            vals = np.interp(src_x, np.nonzero(valid)[0], row[valid])
            vals = (vals + 0.5) * scale_h - 0.5
            # a target column is only valid if both source neighbours are valid
            ok = valid[lo] & valid[hi]
            out[c, ok] = np.clip(vals[ok], 0, out_h - 1)
        return out

    def __call__(self, results):
        assert len(self.target_size) == 2, f"Only 2D images are supported for ResizeWithCoordinatesd. \
            Got target_size={self.target_size}"

        img = results['img']
        in_h, in_w = img.shape[-2], img.shape[-1]
        if in_w == 1024:
            # random crop to 512 because it would change the aspect ratio and distort the retina too much otherwise; also, many datasets have 512 width and this allows to use the same resizing for all datasets
            x0 = np.random.randint(0, in_w - 512 + 1)
            img = img[:, :, x0:x0+512]
            if 'gt_semantic_seg' in results:
                results['gt_semantic_seg'] = results['gt_semantic_seg'][:, :, x0:x0+512]
            if 'gt_surface' in results:
                results['gt_surface'] = results['gt_surface'][:, x0:x0+512]
            if 'gt_fluids' in results:
                results['gt_fluids'] = results['gt_fluids'][:, :, x0:x0+512]
            in_w = 512
            results['crop_x0'] = results.get('crop_x0', 0) + x0  # AnnotationConvention: record it

        # AnnotationConvention patch: record the resize factors (target / source) so boundary
        # errors can be converted back to source pixels and um. 1.0 when nothing is resized.
        # Multiplied onto an earlier factor (data.ResampleToSpacing), so the product maps the
        # network frame back to the stored source pixels.
        results['scale_h'] = results.get('scale_h', 1.0) * float(self.target_size[0]) / in_h
        results['scale_w'] = results.get('scale_w', 1.0) * float(self.target_size[1]) / in_w
        if (in_h, in_w) == tuple(self.target_size):
            return results
        results['img'] = self._resize_array(img, self.mode)

        for key in self.keys:
            if key == 'gt_semantic_seg':
                results[key] = self._resize_array(results[key], 'nearest')
            elif key == 'gt_fluids':
                results[key] = self._resize_array(results[key], 'nearest')
            elif key == 'gt_surface':
                results[key] = self._resize_surface(results[key], in_h, in_w)
        return results


class ConvertToTorch(object):
    """ConvertToTorch
    """
    def convert_from_monai_to_torch(self, results):
        """Convert results from MONAI format to PyTorch format."""
        # Convert MONAI MetaTensor to PyTorch Tensor
        for key in results.keys():
            if isinstance(results[key], MetaTensor):
                results[key] = results[key].as_tensor()
            elif isinstance(results[key], np.ndarray):
                results[key] = torch.from_numpy(results[key])
        # gt_surface coordinates must stay float32 to match the float32 model output
        # in the boundary regression (Huber) loss. Some coordinate augmentations
        # (e.g. polynomial flattening) upcast the surface to float64, which otherwise
        # surfaces as "Found dtype Double but expected Float" in backward.
        if 'gt_surface' in results and isinstance(results['gt_surface'], torch.Tensor) \
                and results['gt_surface'].dtype == torch.float64:
            results['gt_surface'] = results['gt_surface'].float()
        #if 'gt_semantic_seg' in results:
        #    assert results['gt_semantic_seg'].dtype == torch.uint8, \
        #        f"Expected gt_semantic_seg to have dtype uint8, got {results['gt_semantic_seg'].dtype} \
        #            for image {results['filename']}"
        return results
    
    def __call__(self, results):
        """Convert results from MONAI format to PyTorch format."""
        return self.convert_from_monai_to_torch(results)
    
class AverageChannels():
    def __init__(self, num_channels=None, weights=None):
        self.num_channels = num_channels
        weights = weights/weights.sum()
        self.weights = weights

    def __call__(self, results):
        img = results['img']
        if self.num_channels is not None:
            assert img.shape[0] == self.num_channels
        if self.weights is not None:
            assert len(self.weights) == img.shape[0]
            if len(self.weights.shape) == 1:
                if len(img.shape) == 3:
                    self.weights = self.weights[:, None, None]
                elif len(img.shape) == 4:
                    self.weights = self.weights[:, None, None, None]
            img = (img * self.weights).sum(0, keepdim=True)
        else:
            img = img.mean(0, keepdim=True)
        results['img'] = img
        return results
    

class RandTransposed():
    def __init__(self, keys, indices, prob=0.5):
        self.keys = keys
        self.indices = indices
        self.prob = prob
    def __call__(self, data, lazy=False):
        if lazy:
            # Lazy mode does not support random transformations
            return data
        
        if np.random.rand() < self.prob:
            for key in self.keys:
                if key in data:
                    data[key] = np.transpose(data[key], self.indices)
        return data


class RandSpatialCropdWithRelativeCoordinates(RandSpatialCropd):
    def __init__(self, keys, roi_size, max_roi_size=None, random_center=True, random_size=False, lazy=False):
        super().__init__(keys, roi_size, max_roi_size, random_center, random_size, lazy=False)
        self.last_borders_cropped = None

    def __call__(self, data, lazy):
        d = super().__call__(data, lazy)
        # The center can be computed from the stored start indices and roi_size
        self.last_borders_cropped = self.pop_transform(d, 'img', False)['extra_info']['cropped']
        d['borders_cropped'] = self.last_borders_cropped
        if 'gt_surface' in d and ((type(d['gt_surface']) == np.ndarray)):
            d['gt_surface'] -= self.last_borders_cropped[0]
        return d

    def get_last_borders_cropped(self):
        return self.last_borders_cropped
    
class RandCropByPosNegLabelWithRelativeCoordinatesd(RandCropByPosNegLabeld):
    def __init__(self, keys, label_key, spatial_size, pos, neg, num_samples, image_key=None, image_threshold=1.0, lazy=False):
        super().__init__(keys, label_key, spatial_size, pos, neg, num_samples, image_key, image_threshold, lazy=lazy)
        self.last_borders_cropped = None

    def __call__(self, data, lazy):
        d = super().__call__(data, lazy)
        # The center can be computed from the stored start indices and roi_size
        assert len(d)==1
        d = d[0]
        self.last_borders_cropped = self.cropper.pop_transform(d, 'img', False)['extra_info']['extra_info']['cropped']
        d['borders_cropped'] = self.last_borders_cropped
        if 'gt_surface' in d and ((type(d['gt_surface']) == np.ndarray)):
            d['gt_surface'] -= self.last_borders_cropped[0]
        return d

    def get_last_borders_cropped(self):
        return self.last_borders_cropped

from monai.transforms import generate_spatial_bounding_box



def apply_warping_transformation(
    img, 
    poly_start, 
    poly_fit_target, 
    padding_mode='zeros', 
    mode_interp='bilinear'):
    """
    """
    deformation_field = poly_fit_target - poly_start # (W,)
    # Apply deformation field to img using grid sampling
    H, W = img.shape
    grid_y, grid_x = torch.meshgrid(torch.arange(H, device=img.device), torch.arange(W, device=img.device), indexing='ij')
    grid_x = grid_x.float()
    grid_y = grid_y.float() + deformation_field[None, :]
    # Normalize grid to [-1, 1]
    grid_x = 2.0 * grid_x / (W - 1) - 1.0
    grid_y = 2.0 * grid_y / (H - 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1) # (H, W, 2)
    img_transformed = torch.nn.functional.grid_sample(
        img[None, None], 
        grid[None], 
        align_corners=True,
        padding_mode=padding_mode,
        mode=mode_interp).squeeze()
    return img_transformed

def get_flattening_polynomials(*scaling_factors, layer_positions, degree=2, device='cpu', mask=None):
    layer_positions = layer_positions.squeeze() # (N_layers, W)
    assert len(layer_positions.shape) == 2, "Expected layer_positions to have shape (N_layers, W)"
    if type(layer_positions) == np.ndarray:
        layer_positions = torch.from_numpy(layer_positions).float().to(device)
    avg_position = -layer_positions[1:].mean(0, keepdim=True) # (1, W)
    # fit a 2nd degree polynomial to the average position to get overall curvature trend
    W = layer_positions.shape[1]
    mid = W // 2
    # mid center the x coordinates
    x = torch.linspace(-1, 1., W).float().to(device) # (W,)
    x_np = x.cpu().numpy()
    y_np = avg_position.squeeze().cpu().numpy()
    if mask is not None:
        # mask: (W,) boolean, True where layer positions are valid; fit only on those columns
        mask_np = mask.cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
        mask_np = mask_np.astype(bool)
        coeffs = np.polyfit(x_np[mask_np], y_np[mask_np], deg=degree)
    else:
        coeffs = np.polyfit(x_np, y_np, deg=degree)
    poly_fit = np.polyval(coeffs, x_np) # (W,)

    assert len(scaling_factors) <= degree, "Number of scaling factors should be less than or equal to the degree of the polynomial fit."
    coeffs_flattened = coeffs.copy()
    for i, scale in enumerate(scaling_factors):
        coeffs_flattened[i] = coeffs[i] * scale    

    poly_fit_flattened = np.polyval(coeffs_flattened, x.cpu().numpy()) # (W,)
    # Inverse deformation to layer positions
    poly_fit = torch.from_numpy(poly_fit).float().to(device)
    poly_fit_flattened = torch.from_numpy(poly_fit_flattened).float().to(device)
    return poly_fit, poly_fit_flattened

def flatten_retina( *scaling_factors, img, layer_positions, degree=2, device='cpu'):
    """
    layer_positions: (N_layers, W)
    Apply a flattening transformation to the predicted layer positions to enforce a more planar structure. 
    Get general trend of all retinal boundaries  (except ILM)
    """
    poly_fit, poly_fit_flattened = get_flattening_polynomials(
        *scaling_factors, 
        layer_positions=layer_positions, 
        degree=degree, device=device)
    img_flattened = apply_warping_transformation(
        img, poly_fit, poly_fit_flattened, padding_mode='border')
    dy = torch.from_numpy(poly_fit_flattened.cpu().numpy() - poly_fit.cpu().numpy()).float().to(device)
    boundary_positions_flat = layer_positions - dy[None, :]
    return img_flattened, boundary_positions_flat, (poly_fit, poly_fit_flattened)

def estimate_retina_surfaces(img, sigma=(3.0, 6.0), smooth_cols=15, rpe_frac=0.8):
    """Label-free per-column retina extent from image intensity alone.

    Stands in for the GT ILM / lowest boundary wherever an augmentation only needs to know
    roughly where the retina is (the train crop and the flattening), so a fully unsupervised arm
    does not read annotations there. Classical OCT pre-processing, no learning:

      1. robust [0, 1] rescale (1st / 99.5th percentile) and anisotropic Gaussian smoothing
         (stronger laterally, to bridge vessel shadows);
      2. Otsu threshold on the smoothed image separates tissue from vitreous / noise floor;
      3. top  = first above-threshold row per column (~ ILM);
         rpe  = DEEPEST row at or below `top` whose smoothed intensity reaches `rpe_frac` of the
                column maximum (~ RPE/BM: the deepest strongly reflective band; the choroid below
                is dimmer). NOT the brightest row: on OCTA500 (RTVue) and over PEDs / detachments
                the RNFL is often the brightest band, and argmax picked it in 18% of 6 mm columns.
                Measured on 800 train B-scans vs the last GT boundary: median bias
                +2 px (3 mm) / +6 px (6 mm), >20 px off in 0.8% / 6.8% of columns;
      4. a lateral median filter over the valid columns rejects isolated misses.

    Rows that are uniformly saturated (border artefacts, e.g. Chiu2015) are ignored.

    Args:
        img: (H, W) or (1, H, W) array / tensor, any intensity range.
    Returns:
        top, rpe: (W,) float32 row positions; valid: (W,) bool, False where a column holds no
        tissue above threshold. top/rpe are meaningless where valid is False.
    """
    from scipy.ndimage import median_filter
    from skimage.filters import threshold_otsu
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    x = np.asarray(img, dtype=np.float32).squeeze()
    assert x.ndim == 2, f"Expected a 2D image, got shape {x.shape}"
    H, W = x.shape
    lo, hi = np.percentile(x, [1.0, 99.5])
    x = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    saturated_rows = (x >= 0.999).all(axis=1)
    x[saturated_rows] = 0.0
    s = gaussian_filter(x, sigma=sigma)
    try:
        thr = threshold_otsu(s)
    except ValueError:  # constant image
        return (np.zeros(W, np.float32), np.zeros(W, np.float32), np.zeros(W, bool))
    above = s > thr
    valid = above.any(axis=0)
    top = np.argmax(above, axis=0)
    rows = np.arange(H)[:, None]
    below = np.where(rows >= top[None], s, -1.0)
    bright = below >= rpe_frac * below.max(axis=0, keepdims=True)
    rpe = H - 1 - np.argmax(bright[::-1], axis=0)
    top = top.astype(np.float32)
    rpe = rpe.astype(np.float32)
    if valid.sum() > smooth_cols:
        top[valid] = median_filter(top[valid], size=smooth_cols, mode='nearest')
        rpe[valid] = median_filter(rpe[valid], size=smooth_cols, mode='nearest')
    return top, rpe, valid


class RandFlattenRetinad():
    def __init__(self, order, prob=0.5, keys=['img', 'gt_semantic_seg'], 
                 interpolation={'img':'bilinear', 'gt_semantic_seg':'nearest'},
                 surface_key='gt_surface', shift_surface_keys=()):
        """`surface_key` is what the flattening polynomial is fitted to: 'gt_surface' (the GT
        boundaries) or 'retina_est' (label-free, LabelFreeGeometryReader). `shift_surface_keys`
        are further per-column surfaces moved by the same warp so they stay aligned with the
        image, e.g. gt_surface when the fit uses retina_est."""
        self.order = order
        self.prob = prob
        self.ndims = 2
        self.keys = keys
        self.surface_key = surface_key
        self.shift_surface_keys = tuple(k for k in shift_surface_keys if k != surface_key)
        self.device = 'cpu'
        self.interpolation = interpolation
        
    def __call__(self, data):
        if np.random.rand() < self.prob:
            assert "img" in data, "Key 'img' not found in data."
            boundary_positions = data[self.surface_key] # (C, W)
            # check if they have channel dimension
            boundary_positions_has_channel = False
            if len(boundary_positions.shape) == 3 and self.ndims == 2:
                boundary_positions_has_channel = True
                assert boundary_positions.shape[0] == 1, "Expected boundary_positions to have shape (1, C, W) but got {}".format(boundary_positions.shape)
                
            scale_factors = [np.random.rand()*0.1 for _ in range(self.order)]

            # columns with negative boundary values are unsegmented (e.g. A2A border
            # B-scans); only fit the polynomial on valid columns
            bp = np.asarray(boundary_positions).squeeze() # (C, W)
            # AnnotationConvention patch: in the shared boundary frame a sample leaves whole
            # slots unannotated (all < 0). Fit only on the slots it annotates (the original
            # required every row valid, so flattening never fired, and averaged -100 rows in).
            present = (bp >= 0).any(axis=1)
            if present.sum() < 2:
                return data
            bp_fit = bp[present]
            valid_mask = (bp_fit >= 0).all(axis=0) # (W,)
            if valid_mask.sum() < 100:
                return data

            poly_fit, poly_fit_flattened = get_flattening_polynomials(
                *scale_factors,
                layer_positions=bp_fit,
                degree=self.order,
                device=self.device,
                mask=valid_mask)
            dy = poly_fit_flattened.cpu().numpy() - poly_fit.cpu().numpy()
            boundary_positions_flat = boundary_positions - dy[None, :]
            # AnnotationConvention patch: keep unannotated (negative) entries unannotated on the
            # GT path too (the original only did this for retina_est).
            boundary_positions_flat = np.where(np.asarray(boundary_positions) >= 0,
                                               boundary_positions_flat, boundary_positions)

            # add channel dimension back if it was present before
            if boundary_positions_has_channel:
                boundary_positions_flat = boundary_positions_flat[None]
            data[self.surface_key] = boundary_positions_flat
            for k in self.shift_surface_keys:
                if k in data and data[k] is not None:
                    other = data[k]
                    # keep unannotated (negative) entries unannotated
                    data[k] = np.where(np.asarray(other) >= 0, other - dy.reshape((1,) * (np.ndim(other) - 1) + (-1,)), other)

            # integer label maps must keep their integer dtype after the float warp,
            # otherwise the default collate sees mixed uint8/float32 across the batch.
            integer_keys = ('gt_semantic_seg', 'gt_fluids')
            for k in self.keys:
                assert k in data, f"Key '{k}' not found in data."
                item = data[k]
                if len(item.shape) == 3 and self.ndims == 2:
                    assert item.shape[0] == 1, "Expected item to have shape (1, H, W) but got {}".format(item.shape)
                if k in integer_keys:
                    orig_dtype = data[k].dtype
                    data[k] = data[k].astype(orig_dtype)

                data[k] = apply_warping_transformation(
                    torch.from_numpy(item.squeeze()).float().to(self.device),
                    poly_fit, poly_fit_flattened,
                    padding_mode='border',
                    mode_interp=self.interpolation[k]
                    ).cpu().numpy()[None]
                if k in integer_keys:
                    # round to nearest integer and restore the original integer dtype
                    data[k] = data[k].round().astype(orig_dtype)
                    
        return data

from monai.data.meta_tensor import MetaTensor
from scipy.ndimage import gaussian_filter
def threshold_select_fn(x):
    #print(x.shape) # percentile = 99 maybe for HomeOCT and Spectralis?
    percentile = 97
    ndim = x.ndim
    # crop to accelarate processing
    if ndim == 4:
        # use H, 32, 32 crop.
        _, H, W, D = x.shape
        
        if type(x)== np.ndarray:
            p90 = np.percentile(x, percentile)
        elif type(x)== torch.Tensor  or type(x) == MetaTensor:
            p90 = torch.quantile(x, percentile/100)
        else:
            raise TypeError(f"Unsupported type {type(x)} for threshold_select_fn")
    elif ndim == 3:
        # use H, W crop.
        _, H, W = x.shape
        if type(x)== np.ndarray:
            p90 = np.percentile(x, percentile)
        elif type(x)== torch.Tensor  or type(x) == MetaTensor:
            p90 = torch.quantile(x, percentile/100)
        else:
            raise TypeError(f"Unsupported type {type(x)} for threshold_select_fn")
    elif ndim == 2:
        # use H, W crop.
        H, W = x.shape
        if type(x)== np.ndarray:
            p90 = np.percentile(x, percentile)
        elif type(x)== torch.Tensor or type(x) == MetaTensor:
            p90 = torch.quantile(x, percentile/100)
    else:
        raise ValueError(f"Unsupported number of dimensions {ndim} for threshold_select_fn")
    x = x > p90
    #x = binary_erosion(x, np.ones((3,3)))
    return x

def get_bounding_box(image, select_fn=threshold_select_fn, target_height=None, verbose=True, sigma=5):
    """Get the bounding box of the foreground in the image.
    
    image: np.ndarray or torch.Tensor either 2D or 3D.
    select_fn: function to select the foreground.
    target_height: if provided, the bounding box height must not exceed this value. 
    The bbox height will be adjusted to this value.
    
    
    returns: tuple of slices for each dimension.
    """
    if isinstance(image, np.ndarray):
        # smooth image to remove noise
        image = gaussian_filter(image, sigma=sigma)
        mask = select_fn(image)
    elif isinstance(image, torch.Tensor) or isinstance(image, MetaTensor):
        image = gaussian_filter(image.cpu().numpy(), sigma=sigma)
        mask = select_fn(image)
    else:
        raise TypeError(f"Unsupported type {type(image)} for get_bounding_box")
    assert len(mask.shape) in [2, 3], f"Expected 2D or 3D image, got {len(mask.shape)}D"
    coords = np.argwhere(mask) # shape (N, 3) for 3D, (N, 2) for 2D
    if coords.size == 0:
        return None  # No foreground found
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0) - 1
    
    if target_height is not None:
        bbox_height = max_coords[0] - min_coords[0] 
        assert bbox_height <= 1.2 * target_height, f"Bounding box: {min_coords[0]}-{max_coords[0]} exceeds the allowed height \
            {target_height} which the model can process. Are you certain that the bounding box covers only the retina?"
        if bbox_height > target_height:
            # Adjust the bounding box by removing slices from the top
            print('Adjusting bounding box height from', bbox_height, 'to', target_height)
            difference = bbox_height - target_height
            min_coords[0] += difference
            
        # Adjust the bounding box height to the target height
        if bbox_height < target_height:
            # Center the bounding box vertically
            center = (min_coords[0] + max_coords[0]) // 2
            half_height = target_height // 2
            # make sure the bounding box does not go out of bounds
            expected_min_coord = center - half_height # can be negative
            expected_max_coord = center + half_height
            min_coord_prelim = max(0, expected_min_coord)
            delta_min_coord = min_coord_prelim - expected_min_coord # either 0 or positive
            if verbose:
                print('Original min coord:', min_coords[0])
                print('Original max coord:', max_coords[0])
                print('Center:', center)
                print('Expected min coord:', expected_min_coord)
                print('Expected max coord:', expected_max_coord)
                print('Delta min coord:', delta_min_coord)
            expected_max_coord = expected_max_coord + delta_min_coord
            max_coord_prelim = min(image.shape[0], expected_max_coord) 
            delta_max_coord = expected_max_coord - max_coord_prelim
            min_coord_prelim = min_coord_prelim - delta_max_coord
            if verbose:
                print('Min coord: ', min_coord_prelim)
                print('Max coord: ', max_coord_prelim)
            new_bbox_height = max_coord_prelim - min_coord_prelim
            assert new_bbox_height == target_height, \
                f"Expected bounding box height {target_height}, got {new_bbox_height} with ({min_coord_prelim}, {max_coord_prelim})"
            min_coords[0] = min_coord_prelim
            max_coords[0] = max_coord_prelim
    return tuple(slice(min_coord, max_coord) for min_coord, max_coord in zip(min_coords, max_coords))

class CenterCropd():
    def __init__(self, spatial_size, keys=['img'], ndim=2):
        self.spatial_size = spatial_size
        self.keys = keys
        self.ndim = ndim
    
    def __call__(self, data):
        img_shape = data[self.keys[0]].shape
        if self.ndim == 2:
            assert len(img_shape) >= 2, f"Expected image with at least 2 dimensions, got {len(img_shape)}"
            center = [img_shape[-2]//2, img_shape[-1]//2]
            left = center[1] - self.spatial_size[1]//2
            right = center[1] + self.spatial_size[1]//2
            top = center[0] - self.spatial_size[0]//2
            bottom = center[0] + self.spatial_size[0]//2
            for k in self.keys:
                data[k] = data[k][..., top:bottom, left:right]
            if 'gt_surface' in data and ((type(data['gt_surface']) == np.ndarray) or (issubclass(type(data['gt_surface']), torch.Tensor))):
                data['gt_surface'] = data['gt_surface'][..., left:right]
                data['gt_surface'] -= top
        elif self.ndim == 3:
            center = [img_shape[-3]//2, img_shape[-2]//2, img_shape[-1]//2]
            raise NotImplementedError("CenterCropd for 3D images is not implemented yet.")
        return data

class FixedCrop:
    def __init__(self, h0, hend, w0, wend, d0=None, dend=None, keys=['img'], ndim=2):
        self.keys = keys # optionally 'gt_semantig_seg'. never gt_surface
        assert not ('gt_surface' in keys), "gt_surface should not be in keys for FixedCrop as it is handled separately."
        self.h0 = h0
        self.hend = hend
        self.w0 = w0
        self.wend = wend
        self.d0 = d0
        self.dend = dend
        self.ndim = ndim
        
    def __call__(self, data):
        for k in self.keys:
            data[k] = data[k][..., self.h0:self.hend, self.w0:self.wend]
        if 'gt_surface' in data and ((type(data['gt_surface']) == np.ndarray) or (issubclass(type(data['gt_surface']), torch.Tensor))):
            data['gt_surface'] = data['gt_surface'][..., self.w0:self.wend]
            data['gt_surface'] -= self.h0
        return data
    

class CropRetinaBbox():
    def __init__(self, keys, source_key, spatial_size, ndim):
        self.keys = keys
        self.source_key = source_key
        self.patch_size = spatial_size
        self.ndim = ndim
    

    def __call__(self, data):
        file_name = data.get('filename_or_obj', None)
        image_size = data[self.source_key].shape[1:]
        img = data[self.source_key]
        if type(img) == np.ndarray:
            img_for_bbox_comp = img.copy()
        else:
            img_for_bbox_comp = img.detach().cpu().numpy().copy()
        
        if self.ndim == 3:
            image_height, image_width, image_depth = image_size
        elif self.ndim == 2.5:
            image_depth, image_height, image_width = img.shape
            middle_slice = image_depth // 2
            img_for_bbox_comp = img_for_bbox_comp[middle_slice]
        elif self.ndim in [2, 2.0]:
            image_height, image_width = image_size
        assert self.ndim in [2, 2.5], f"ndim==3 not supported yet. Got ndim={self.ndim}"
        
        
        if len(img.shape) in [3, 4] and self.ndim in [2, 2.0]:
            ndims0 = len(img_for_bbox_comp.shape)
            img_for_bbox_comp = img_for_bbox_comp.squeeze()
            img = img.squeeze()
            assert len(img_for_bbox_comp.shape) == 2, f"Expected image to have shape (H, W) but got {img_for_bbox_comp.shape}"
        else:
            ndims0 = len(img.shape)
            
        # random crop width
        if self.patch_size[-1] < image_width:
            x0 = np.random.randint(0, image_width - self.patch_size[-1], size=1)[0]
            x1 = x0 + self.patch_size[-1]
            img = img[..., x0:x1]
        else:
            x0, x1 = 0, image_width
            
        bbox_slice = get_bounding_box(img_for_bbox_comp, target_height=self.patch_size[0], verbose=False)
        b_start, b_end = bbox_slice[0].start, bbox_slice[0].stop
        if self.ndim == 2.5:
            img = img[:, b_start:b_end, :]
        else:
            img = img[b_start:b_end, :]
        
        while len(img.shape) < ndims0:
            img = img[None]
        data[self.source_key] = img
        
        self.last_borders_cropped = (b_start, b_end)
        data['borders_cropped'] = b_start + b_end
        if 'gt_surface' in data and (((type(data['gt_surface']) == np.ndarray)) or (issubclass(type(data['gt_surface']), torch.Tensor))):
            data['gt_surface'] -= self.last_borders_cropped[0]
            data['gt_surface'] = data['gt_surface'][..., x0:x1]
        return data

    def get_last_borders_cropped(self):
        return self.last_borders_cropped
    
from scipy.ndimage import zoom


class CropCareLessWithRelativeCoordinatesd():
    def __init__(self, 
                 keys, 
                 source_key, 
                 select_fn, 
                 spatial_size,
                 max_portion_outside_of_retina=0.75, 
                 try_fit_retina=False,
                 retina_source='gt',
                 intensity_margin_bottom=10):
        """`retina_source` decides where the retina-aware vertical placement gets the retina
        extent from: 'gt' (gt_surface, else the RETOUCH bbox; the historical behaviour) or
        'intensity' (the label-free `retina_est` attached by LabelFreeGeometryReader; neither
        gt_surface nor the bbox is read). The intensity bottom (~RPE/BM) is off by >20 px in a few
        % of columns on pathological scans, hence `intensity_margin_bottom` px of extra depth."""
        assert retina_source in ('gt', 'intensity'), retina_source
        self.retina_source = retina_source
        self.intensity_margin_bottom = intensity_margin_bottom
        self.keys = keys
        self.source_key = source_key
        self.select_fn = select_fn
        self.patch_size = spatial_size
        self.alpha = max_portion_outside_of_retina
        self.ndim = len(spatial_size)
        self.try_fit_retina = try_fit_retina
    
    def _adjust_crop(self, b_start, b_end, image_size):
        i = 0
        if (b_end[i] - b_start[i]) < self.patch_size[i]:
            if b_start[i] == 0:
                b_end[i] = self.patch_size[i]
            elif b_end[i] == image_size[i]:
                b_start[i] = image_size[i] - self.patch_size[i]
            else:
                d = self.patch_size[i] - (b_end[i] - b_start[i])
                if d > 0:
                    b_start[i] -= d // 2
                    b_end[i] += d - d // 2
        return b_start, b_end

    def _failsafe(self, b_start, b_end, image_size):
        i = 0
        if (b_end[i] - b_start[i]) != self.patch_size[i]:
            print(f"Warning: Bounding box size {(b_end[i] - b_start[i])} does not match patch size {self.patch_size[i]}. Adjusting to center crop.")
            b_start[i] = (image_size[i] - self.patch_size[i]) // 2
            b_end[i] = b_start[i] + self.patch_size[i]
        elif b_end[i] > image_size[i]:
            print(f"Warning: Bounding box end {b_end[i]} exceeds image size {image_size[i]}. Adjusting.")
            b_end[i] = image_size[i]
            b_start[i] = image_size[i] - self.patch_size[i]
        elif b_start[i] < 0:
            print(f"Warning: Bounding box start {b_start[i]} is negative. Adjusting.")
            b_start[i] = 0
            b_end[i] = self.patch_size[i]
        return b_start, b_end

    @staticmethod
    def _valid_bbox(data):
        """Return (ymin, ymax) if data carries a usable retina box, else None.

        The box is the precomputed axial extent attached by BBoxSliceReader
        (RETOUCH). Datasets without one carry the dummy [-1, -1], which is rejected
        here so the caller falls back to the full-height default.
        """
        bbox = data.get('bbox', None)
        if bbox is None:
            return None
        try:
            ymin, ymax = int(bbox[0]), int(bbox[1])
        except (TypeError, ValueError, IndexError):
            return None
        if ymin < 0 or ymax <= ymin:
            return None
        return ymin, ymax

    def _intensity_extent(self, data, image_height, xlimits):
        """(ymin, ymax) of the label-free retina estimate over columns [xmin, xmax), or None."""
        est = data.get('retina_est', None)
        if est is None:
            return None
        xmin, xmax = xlimits
        top, rpe = np.asarray(est[0][xmin:xmax]), np.asarray(est[1][xmin:xmax])
        ok = (top >= 0) & (rpe >= 0)
        if not ok.any():
            return None
        ymin = int(np.clip(top[ok].min(), 0, image_height - 1))
        ymax = int(np.clip(rpe[ok].max() + self.intensity_margin_bottom, ymin + 1, image_height - 1))
        return ymin, ymax

    def _has_retina(self, data, xlimits):
        if self.retina_source == 'intensity':
            return self._intensity_extent(data, data[self.source_key].shape[1], xlimits) is not None
        return (data.get('has_surfaces', 0) == 1) or (self._valid_bbox(data) is not None)

    def get_vertical_crop_limits(self, data, image_height, xlimits, zlimits=None):
        xmin, xmax = xlimits
        if self.retina_source == 'intensity':
            if self.ndim != 2:
                raise NotImplementedError("retina_source='intensity' is 2D only")
            extent = self._intensity_extent(data, image_height, xlimits)
            return extent if extent is not None else (0, image_height - 1)
        if 'gt_surface' in data and data.get('has_surfaces', 0) == 1:
            if self.ndim == 3:
                zmin, zmax = zlimits
                ymax = int(data['gt_surface'][-1, xmin:xmax, zmin:zmax].max().item())
                ymin = int(data['gt_surface'][0, xmin:xmax, zmin:zmax].min().item())
            elif self.ndim == 2:
                ymax = int(data['gt_surface'][-1, xmin:xmax].max().item())
                ilm = data['gt_surface'][0, xmin:xmax]
                # ignore values of -1 which indicate no surface detected
                ilm = ilm[ilm >= 0]
                if len(ilm) == 0:
                    #print("Warning: No ILM surface detected in the crop. Using fallback cropping strategy.")
                    ymin = np.maximum(0, ymax - self.patch_size[0])
                else:
                    ymin = int(ilm.min().item())
        elif self._valid_bbox(data) is not None:
            # No layer surfaces (e.g. RETOUCH): use the precomputed retina bbox,
            # clamped to the image, to focus the vertical crop on the retina.
            ymin, ymax = self._valid_bbox(data)
            ymin = int(np.clip(ymin, 0, image_height - 1))
            ymax = int(np.clip(ymax, ymin + 1, image_height - 1))
        else:
            ymax = image_height - 1
            ymin = 0
        return ymin, ymax

    def _sample_vertical_start(self, ymin, ymax, image_height):
        """Pick the axis-0 start of a patch-high crop that covers the retina.

        ``ymin``/``ymax`` are the retina vertical limits (from gt_surface or the
        precomputed bbox). When ``try_fit_retina`` is set and the whole retina
        fits within the patch, sample a start that keeps it fully inside;
        otherwise fall back to a start that leaves the configured ``alpha``
        portion of the patch as slack outside the retina. Assumes
        ``patch_size[0] < image_height`` (the caller handles the full-height case).
        """
        if self.try_fit_retina:
            # +1 so the deepest surface (row ymax) maps to <= patch_size-1 and stays
            # strictly inside the patch; start == ymax - patch_size would place it on
            # the (excluded) bottom edge row.
            fit_start_min = max(ymax - self.patch_size[0] + 1, 0)
            fit_start_max = min(ymin, image_height - self.patch_size[0])
            if fit_start_min <= fit_start_max:
                return int(np.random.randint(fit_start_min, fit_start_max + 1, size=1)[0])

        ymin_crop = np.maximum(ymin - int(self.patch_size[0] * self.alpha), 0)
        ymin_crop = np.clip(ymin_crop, 0, ymax - 1)
        ymax_crop = np.clip(ymax - int(self.patch_size[0] * (1 - self.alpha)),
                            ymin_crop + 1,
                            image_height - self.patch_size[0])
        ymin_crop = np.clip(ymin_crop, 0, ymax_crop - 1)
        try:
            return int(np.random.randint(ymin_crop, ymax_crop, size=1)[0])
        except ValueError as e:
            print(ymin, ymax, ymin_crop, ymax_crop, image_height, self.patch_size)
            raise e

    def crop_only_larger_dimensions(self, data, image_size=None):
        """Crop only the spatial dimensions that are larger than the patch size.

        Operates on the full ``data`` dict in place so that every spatial key
        (img, gt_semantic_seg, gt_fluids, gt_surface, ...) is handled uniformly,
        and returns the dict (mirrors the main ``__call__`` contract). Axes whose
        patch size is >= the image are kept in full; an axis larger than the patch
        is cropped to patch size. The horizontal axis is cropped at a random
        offset, while the vertical axis is biased toward the retina (via
        gt_surface / bbox) exactly like the main random path, so a tall volume is
        not cropped to a retina-free slab.
        """
        if self.ndim > 2:
            raise NotImplementedError("Cropping for 3D images is not implemented yet.")

        b_start_all = [0] * self.ndim
        b_end_all = [0] * self.ndim

        # Horizontal axis (1) first: full width if the patch is at least as wide
        # as the image, otherwise a random window. get_vertical_crop_limits needs
        # this window to read the retina extent over the kept columns.
        if self.patch_size[1] >= image_size[1]:
            b_start_all[1], b_end_all[1] = 0, image_size[1]
        else:
            b_start_all[1] = int(np.random.randint(0, image_size[1] - self.patch_size[1]))
            b_end_all[1] = b_start_all[1] + self.patch_size[1]

        # Vertical axis (0): full height if the patch is at least as tall as the
        # image; otherwise position the patch-high crop over the retina when
        # retina info exists, falling back to a plain random offset when it does
        # not (preserving the original behaviour for unannotated volumes).
        has_retina = self._has_retina(data, (b_start_all[1], b_end_all[1]))
        if has_retina:
            ymin, ymax = self.get_vertical_crop_limits(
                data, image_size[0], (b_start_all[1], b_end_all[1]))
            if (image_size[0] < self.patch_size[0]) and data['do_crop']: # just ignore patch-size
                b_start_all[0] = ymin
                b_end_all[0] = ymax
            else:
                b_start_all[0] = self._sample_vertical_start(ymin, ymax, image_size[0])
                b_start_all[0] = np.maximum(b_start_all[0], 0)
                b_end_all[0] = b_start_all[0] + self.patch_size[0]
        else:    
            b_start_all[0] = 0
            b_end_all[0] = b_start_all[0] + self.patch_size[0]

        slices = tuple(slice(start, end) for start, end in zip(b_start_all, b_end_all))
        for key in self.keys:
            if 'prompt' in key:
                continue
            if key in data:
                if key == 'gt_surface':
                    # surface stores a row coordinate per column: crop the width axis
                    # only and shift the row values by the vertical crop offset.
                    data[key] = data[key][(...,) + slices[1:]]
                    if (type(data[key]) == np.ndarray) or issubclass(type(data[key]), torch.Tensor):
                        data[key] = data[key] - b_start_all[0]
                    continue
                data[key] = data[key][(...,) + slices]

        self.last_borders_cropped = b_start_all + b_end_all
        data['borders_cropped'] = b_start_all + b_end_all
        return data
    
    def apply_crop(self, data, b_start, b_end):
        assert (np.array(b_start + b_end)>=0).all(), \
            f"Bounding box start indices {b_start} and end indices {b_end} must be non-negative."
        
        slices = tuple(slice(start, end) for start, end in zip(b_start, b_end))
        for key in self.keys:
            if 'prompt' in key:
                continue
            if key in data:
                if key == 'gt_surface':
                    data[key] = data[key][(...,) + slices[1:]]
                    continue
                data[key] = data[key][(...,) + slices]
                assert data[key].shape[-self.ndim:] == tuple(self.patch_size), \
                    f"Expected spatial size {self.patch_size} but got {data[key].shape[-self.ndim:]} for key {key}"
        
        self.last_borders_cropped = b_start + b_end
        data['borders_cropped'] = b_start + b_end
        if 'gt_surface' in data and (((type(data['gt_surface']) == np.ndarray)) or (issubclass(type(data['gt_surface']), torch.Tensor))):
            data['gt_surface'] -= self.last_borders_cropped[0]
        if 'prompt_coords' in data:
            assert len(data['prompt_coords'].shape) == 3, f"Expected prompt_coords to have shape (N_boundaries, 2, N_prompts), \
                got {data['prompt_coords'].shape}"
            data['prompt_coords'][:, 1] -= self.last_borders_cropped[0]
            x0, x1 = self.last_borders_cropped[1], self.last_borders_cropped[3]
            mask = (data['prompt_coords'][:, 0] >= x0) & (data['prompt_coords'][:, 0] < x1)
            data['prompt_coords'][:, 0] -= x0
            data['prompt_coords'] = data['prompt_coords'] * mask[:, None]
        if 'gt_semantic_seg' in data:
            assert data['gt_semantic_seg'].dtype == torch.uint8 or data['gt_semantic_seg'].dtype == np.uint8, \
                f"Expected gt_semantic_seg to have dtype uint8, got {data['gt_semantic_seg'].dtype}"
        return data
    
    def __call__(self, data):
        data = self._crop(data)
        # retina_est is per-column at the ORIGINAL width and differs across datasets; it only
        # serves the placement above, and would break the collate if it stayed.
        data.pop('retina_est', None)
        return data

    def _crop(self, data):
        if 'gt_semantic_seg' in data:
            assert data['gt_semantic_seg'].dtype == torch.uint8 or data['gt_semantic_seg'].dtype == np.uint8, \
                f"Expected gt_semantic_seg to have dtype uint8, got {data['gt_semantic_seg'].dtype}"
                
        file_name = data.get('filename_or_obj', None)
        image_size = data[self.source_key].shape[1:]
        if self.ndim == 3:
            image_height, image_width, image_depth = image_size
        elif self.ndim == 2:
            image_height, image_width = image_size
        
        # Crop only the dimensions that are larger than the patch size. The
        # vertical crop is biased toward the retina inside this helper, so the
        # bbox/gt_surface is honoured without a separate (and patch-size-asserting)
        # apply_crop pass.
        if any(self.patch_size[i] >= image_size[i] for i in range(self.ndim)):
            return self.crop_only_larger_dimensions(data, image_size=image_size)
        
        if self.select_fn == 'random':
            b_start = [None] * self.ndim
            _limits = [None] * self.ndim
            for i in list(np.arange(1, self.ndim)):
                b_start[i] = np.random.randint(
                    0, 
                    np.clip(data[self.source_key].shape[i+1] - self.patch_size[i], 1, None),
                    size=1)[0]
                _limits[i] = (b_start[i], b_start[i] + self.patch_size[i])
            
            ymin, ymax = self.get_vertical_crop_limits(data, image_height, _limits[1], _limits[2] if self.ndim==3 else None)
            if (self.patch_size[0] - data[self.source_key].shape[1]) >= 0:
                b_start[0] = 0
            else:
                b_start[0] = self._sample_vertical_start(ymin, ymax, image_height)

            b_end = [b_start[i] + self.patch_size[i] for i in range(self.ndim)]
        else:    
            b_start, b_end = generate_spatial_bounding_box(data[self.source_key], self.select_fn, allow_smaller=False)
            for i in range(1, self.ndim):
                if (self.patch_size[i] - data[self.source_key].shape[i+1]) >= 0:
                    raise ValueError(f"Spatial size {self.patch_size[i]} is larger than the image size {data[self.source_key].shape[i+1]} for key {self.source_key}.")
                else:
                    b_start[i] = np.random.randint(0, data[self.source_key].shape[i+1] - self.patch_size[i])
                    b_end[i] = b_start[i] + self.patch_size[i]

        assert len(image_size) == len(self.patch_size)
        b_start, b_end = self._adjust_crop(b_start, b_end, image_size)
        b_start, b_end = self._failsafe(b_start, b_end, image_size)
        
        data = self.apply_crop(data, b_start, b_end)
        return data

    def get_last_borders_cropped(self):
        return self.last_borders_cropped
    
class DualCropWithRelativeCoordinatesd():
    """Produces a low res+high context and a high res low context crop.
    """
    def __init__(self, keys, source_key, select_fn, spatial_size, max_portion_outside_of_retina=0.75):
        self.keys = keys
        self.source_key = source_key
        self.select_fn = select_fn
        self.patch_size = spatial_size
        self.alpha = max_portion_outside_of_retina
        self.ndim = len(spatial_size)
    


    def get_vertical_crop_limits(self, data, image_height, xlimits, zlimits=None):
        xmin, xmax = xlimits
        if 'gt_surface' in data:
            if self.ndim == 3:
                zmin, zmax = zlimits
                ymax = int(data['gt_surface'][-1, xmin:xmax, zmin:zmax].max().item())
                ymin = int(data['gt_surface'][0, xmin:xmax, zmin:zmax].min().item())
            elif self.ndim == 2:
                ymax = int(data['gt_surface'][-1, xmin:xmax].max().item())
                ymin = int(data['gt_surface'][0, xmin:xmax].min().item())
        else:
            ymax = image_height - 1
            ymin = 0
        return ymin, ymax    
    
    def resize(self, img):
        if type(img) == np.ndarray:
            # use ndimage zoom
            factors = [self.patch_size[i]/img.shape[i+1] for i in range(self.ndim)]
            img = zoom(img, zoom=[1] + factors, order=1)
        elif type(img) == torch.Tensor or issubclass(type(img), torch.Tensor):
            # use torch nn.functional.interpolate
            img = torch.nn.functional.interpolate(img.unsqueeze(0), 
                                                  size=self.patch_size,
                                                  mode='trilinear' if self.ndim==3 else 'bilinear', 
                                                  align_corners=False).squeeze(0)
        else:
            raise ValueError(f"Unsupported data type {type(img)} for resizing.")
        return img
    
    def __call__(self, data):
        file_name = data.get('filename_or_obj', None)
        full_img = data[self.source_key]
        # resize full image to patch_size
        full_img = self.resize(full_img[:, 80:-80])
        
        image_size = data[self.source_key].shape[1:]
        if self.ndim == 3:
            image_height, image_width, image_depth = image_size
        elif self.ndim == 2:
            image_height, image_width = image_size
        
        if self.select_fn == 'random':
            # get lateral limits first.
            b_start = [None] * self.ndim
            _limits = [None] * self.ndim
            for i in list(np.arange(1, self.ndim)):
                b_start[i] = np.random.randint(0, data[self.source_key].shape[i+1] - self.patch_size[i], size=1)[0]
                _limits[i] = (b_start[i], b_start[i] + self.patch_size[i])
            
            # get vertical limits based on the lateral limits
            ymin, ymax = self.get_vertical_crop_limits(data, image_height, _limits[1], _limits[2] if self.ndim==3 else None)
            if (self.patch_size[i] - data[self.source_key].shape[i+1]) >= 0:
                # spatial size is larger than the image size, so we can use the whole image
                b_start[0] = 0
            else:
                # generate a random start index
                
                ymin_crop = np.maximum(ymin - int(self.patch_size[0]*self.alpha), 0) # alpha of the patch size can lie above the retina
                ymax_crop = np.minimum(ymax - int(self.patch_size[0]*(1 - self.alpha)), image_height)  # not more than (1. - alpha) of the patch size can lie below the retina
                ymax_crop = np.clip(ymax_crop, ymin_crop + 1, image_height - self.patch_size[0])
                ymin_crop = np.clip(ymin_crop, 0, ymax_crop-1)
                try:
                    b_start[0] = np.random.randint(ymin_crop, ymax_crop, size=1)[0]
                except ValueError as e:
                    print(ymin, ymax, ymin_crop, ymax_crop, image_height, self.patch_size)
                    raise e         
            b_end = [b_start[i] + self.patch_size[i] for i in range(self.ndim)]
        else:
            raise NotImplementedError("Only 'random' select_fn is implemented for DualCropWithRelativeCoordinatesd.")
        
        assert len(image_size) == len(self.patch_size)
        # increase bounding box size to get the spatial_size
        #b_start, b_end = self._adjust_crop(b_start, b_end, image_size)
        #b_start, b_end = self._failsafe(b_start, b_end, image_size)
        
        assert (np.array(b_start + b_end)>=0).all(), \
            f"Bounding box start indices {b_start} and end indices {b_end} must be non-negative."
        
        
        # crop items in keys
        for key in self.keys:
            if key in data:
                slices = tuple(slice(start, end) for start, end in zip(b_start, b_end))
                if key == 'gt_surface':
                    # remove height dimension for gt_surface as it has shape (C, W, D) for 3D and (C, W) for 2D
                    data[key] = data[key][(...,) + slices[1:]]
                    continue
                data[key] = data[key][(...,) + slices]
                assert data[key].shape[-self.ndim:] == tuple(self.patch_size), \
                    f"Expected spatial size {self.patch_size} but got {data[key].shape[-self.ndim:]} for key {key}"
        
        
        # The center can be computed from the stored start indices and roi_size
        self.last_borders_cropped = b_start + b_end # [b_start] + [b_end]
        data['borders_cropped'] = b_start + b_end
        if 'gt_surface' in data and (((type(data['gt_surface']) == np.ndarray)) or (issubclass(type(data['gt_surface']), torch.Tensor))):
            data['gt_surface'] -= self.last_borders_cropped[0]
        data['img'] = np.concatenate([data['img'], full_img], axis=0)
        return data

    def get_last_borders_cropped(self):
        return self.last_borders_cropped
    
    
import time
try:
    profile
except NameError:
    def profile(func):
        return func

class RandFlipWithCoordinatesd():
    """Randomly flips the image and its corresponding coordinates.
    
    The first axis for all arrays must be the channel axis. 
    E.g. 3D images may have shape (C, H, W, D) and 2D images (C, H, W).
    """
    def __init__(self, keys, prob=0.5, spatial_axis=1):
        self.keys = keys
        self.prob = prob
        self.spatial_axis = np.array(spatial_axis)
        assert (self.spatial_axis > 0).all(), "Flipping along spatial_axis=0 is not supported."
        
    
    def __call__(self, data):
        W = data['img'].shape[-1] # width
        p = np.random.rand()
        # `flipped` is always written (0/1) so the batch can map a crop column back to its
        # original A-scan (fluid_mil.crop_columns_to_bins); a key present in only some
        # samples would break the collate.
        if p >= self.prob:
            data['flipped'] = 0
            return data
        assert 'gt_surface' in data, "gt_surface must be in data to use RandFlipWithCoordinatesd"
        data['flipped'] = 1

        for k in self.keys:
            if 'gt_surface' == k:
                data['gt_surface'] = np.flip(data['gt_surface'], axis=self.spatial_axis).copy()
            elif 'prompt_coords' == k:
                # prompt_coords have shape (N_boundaries, 2, N_prompts) 
                assert len(data['prompt_coords'].shape) == 3, f"Expected prompt_coords to have shape (N_boundaries, 2, N_prompts), \
                    got {data['prompt_coords'].shape}"
                data['prompt_coords'][:, 0] = (W - 1 - data['prompt_coords'][:, 0]) % (W - 1) # % (W - 1) sets previous 0 values back to 0 instead of W-1.
            elif ['img', 'gt_semantic_seg', 'gt_fluids'].__contains__(k):
                if type(data[k]) == torch.Tensor or issubclass(type(data[k]), torch.Tensor):
                    data[k] = data[k].flip(dims=[self.spatial_axis + 1])
                elif type(data[k]) == np.ndarray:
                    data[k] = np.flip(data[k], axis=self.spatial_axis + 1).copy()
                else:
                    raise ValueError(f"Unsupported data type {type(data[k])} for key {k}.")
            else:
                pass
        return data

class CropForeGroundWithRelativeCoordinatesd():
    def __init__(self, keys, source_key, select_fn, spatial_size):
        self.keys = keys
        self.source_key = source_key
        self.select_fn = select_fn
        self.patch_size = spatial_size
        self.ndim = len(spatial_size)
    
    @profile
    def _adjust_crop(self, b_start, b_end, image_size):
        """Adjusts the bounding box to ensure it matches the spatial size.
        If the bounding box is smaller than the spatial size, it expands it
        while keeping it centered. If the bounding box is larger, it crops it
        to the spatial size.
        Args:
            b_start (list): Starting indices of the bounding box.
            b_end (list): Ending indices of the bounding box.
            spatial_size (list): Desired spatial size.
            image_size (list): Size of the original image.
        Returns:
            tuple: Adjusted starting and ending indices of the bounding box.
        """
        i = 0 # check only the first dimension
        #for i in range(len(b_start)):
        if (b_end[i] - b_start[i]) < self.patch_size[i]:
            if b_start[i] == 0:
                b_end[i] = self.patch_size[i]
            elif b_end[i] == image_size[i]:
                b_start[i] = image_size[i] - self.patch_size[i]
            else:
                d = self.patch_size[i] - (b_end[i] - b_start[i])
                if d > 0:
                    b_start[i] -= d // 2
                    b_end[i] += d - d // 2
        return b_start, b_end
    
    @profile
    def _failsafe(self, b_start, b_end, image_size, y_min_surface, y_max_surface, filename=None):
        """Ensures that the bounding box is within the image size and matches the spatial size.

        Args:
            b_start (_type_): 
            b_end (_type_): 
            spatial_size (_type_): 
            image_size (_type_): 
            y_max_surface (int): Maximum value of the surface in the y-direction.

        Returns:
            _type_: _description_
        """
        # center crop if (b_end - b_start) < spatial_size
        
        i = 0 # check only the first dimension
        # Center crop if the bounding box does not match spatial_size
        if (b_end[i] - b_start[i]) != self.patch_size[i]:
            b_start[i] = (image_size[i] - self.patch_size[i]) // 2
            b_end[i] = b_start[i] + self.patch_size[i]
        elif b_end[i] > image_size[i]:
            b_end[i] = image_size[i]
            b_start[i] = image_size[i] - self.patch_size[i]
        elif b_start[i] < 0:
            b_start[i] = 0
            b_end[i] = self.patch_size[i]
        
        # Ensure that y_max_surface is smaller than the bounding box
        if b_end[0] <= y_max_surface:
            remaining_space_bottom = 2#image_size[0] - b_end[0]
            b_end[0] = y_max_surface + np.random.randint(1, remaining_space_bottom)
            b_start[0] = max(0, b_end[0] - self.patch_size[0])
        # Ensure that y_min_surface is larger than the bounding box
        if b_start[0] >= y_min_surface:
            remaining_space_top = 2# b_start[0]
            b_start[0] = y_min_surface - np.random.randint(1, remaining_space_top)
            b_end[0] = min(image_size[0], b_start[0] + self.patch_size[0])
        assert b_end[0] - b_start[0] == self.patch_size[0], \
            f"Expected patch size {self.patch_size[0]} but got {b_end[0] - b_start[0]} filename: {filename}"
        return b_start, b_end
    
    @profile
    def __call__(self, data):
        file_name = data.get('filename_or_obj', None)
        #d = super().__call__(data, lazy)
        #print("CropForeGroundWithRelativeCoordinatesd")
        
        t0 = time.time()
        if self.select_fn == 'random':
            # generate a random bounding box
            b_start = []
            for i in range(self.ndim):
                if (self.patch_size[i] - data[self.source_key].shape[i+1]) >= 0:
                    # spatial size is larger than the image size, so we can use the whole image
                    b_start.append(0)
                else:
                    # generate a random start index
                    b_start += np.random.randint(0, data[self.source_key].shape[i+1] - self.patch_size[i], size=1).tolist()
            b_end = [b_start[i] + self.patch_size[i] for i in range(self.ndim)]
        else:
            b_start, b_end = generate_spatial_bounding_box(data[self.source_key], self.select_fn, allow_smaller=False)
            # keep b_start[0] and b_end[0] as they are.
            # use random values for the other dimensions
            for i in range(1, self.ndim):
                if (self.patch_size[i] - data[self.source_key].shape[i+1]) >= 0:
                    raise ValueError(f"Spatial size {self.patch_size[i]} is larger than the image size {data[self.source_key].shape[i+1]} for key {self.source_key}.")
                else:
                    # generate a random start index
                    b_start[i] = np.random.randint(0, data[self.source_key].shape[i+1] - self.patch_size[i])
                    b_end[i] = b_start[i] + self.patch_size[i]
        t_bbox = time.time()
        
        image_size = data[self.source_key].shape[1:]
        assert len(image_size) == len(self.patch_size),f"Image size {image_size} and patch size {self.patch_size} must have the same length."
        if self.ndim == 3:
            image_height, image_width, image_depth = image_size
        elif self.ndim == 2:
            image_height, image_width = image_size
        # increase bounding box size to get the spatial_size
        b_start, b_end = self._adjust_crop(b_start, b_end, image_size)
        t_adjust = time.time()
        # failsafe
        if 'gt_surface' in data:
            assert len(data['gt_surface'].shape) == (len(data[self.source_key].shape) - 1), \
                f"Surface shape {data['gt_surface'].shape} does not fit img size {data[self.source_key].shape}."
            slice_gt_surf = [slice(start, stop) for start, stop in zip(b_start[1:], b_end[1:])]
            y_max_surface = int(data['gt_surface'][-1][tuple(slice_gt_surf)].max().item())
            y_min_surface = int(data['gt_surface'][0][tuple(slice_gt_surf)].min().item())
        else:
            y_max_surface = image_height - 1
            y_min_surface = 0
        t_get_limits = time.time()

        b_start, b_end = self._failsafe(b_start, b_end, image_size, y_min_surface, y_max_surface, file_name)
        t_failsafe = time.time()

        assert (np.array(b_start + b_end)>=0).all(), \
            f"Bounding box start indices {b_start} and end indices {b_end} must be non-negative."
        
        
        # crop items in keys
        for key in self.keys:
            if key in data:
                slices = tuple(slice(start, end) for start, end in zip(b_start, b_end))
                if key == 'gt_surface':
                    # remove height dimension for gt_surface as it has shape (C, W, D) for 3D and (C, W) for 2D
                    data[key] = data[key][(...,) + slices[1:]]
                    continue
                data[key] = data[key][(...,) + slices]
                assert data[key].shape[-self.ndim:] == tuple(self.patch_size), \
                    f"Expected spatial size {self.patch_size} but got {data[key].shape[-self.ndim:]} for key {key}"
        
        
        # The center can be computed from the stored start indices and roi_size
        #assert len(d)==1
        self.last_borders_cropped = b_start + b_end # [b_start] + [b_end]
        data['borders_cropped'] = b_start + b_end
        if 'gt_surface' in data and (((type(data['gt_surface']) == np.ndarray)) or (issubclass(type(data['gt_surface']), torch.Tensor))):
            data['gt_surface'] -= self.last_borders_cropped[0]
        t_finish = time.time()
        #print(' ')
        #print(f"Time to generate bounding box: {t_bbox - t0:.4f} seconds")
        #print(f"Time to adjust bounding box: {t_adjust - t_bbox:.4f} seconds")
        #print(f"Time to get bounding box limits: {t_get_limits - t_adjust:.4f} seconds")
        #print(f"Time to failsafe bounding box: {t_failsafe - t_get_limits:.4f} seconds")
        #print(f"Time to crop and adjust surface: {t_finish - t_failsafe:.4f} seconds")
        #print(f"Total time for CropForeGroundWithRelativeCoordinatesd: {t_finish - t0:.4f} seconds")
        return data

    def get_last_borders_cropped(self):
        return self.last_borders_cropped
    
    
class MyRandZoomd(RandZoomd):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_zoom = None
        
    def __call__(self, data, lazy=False):
        #if 'gt_surface' in data:
        #    gt_surface = data.pop('gt_surface')
        d = super().__call__(data, lazy)
        if self._do_transform:
            last_zoom = self.rand_zoom._zoom
        else:
            last_zoom = [1, 1]
        d['zoom_factor'] = last_zoom
            
        if 'gt_surface' in d:
                d['gt_surface'] = d['gt_surface'] * last_zoom[0]
        return d
    
    
class CoordsToBoundary():
    """
    """
    def __init__(self, num_enface_scans=208, boundary_classes=np.arange(11)):
        self.num_enface_scans = num_enface_scans
        self.boundary_classes = boundary_classes
    
    def coord2boundary(self, coords):
        if type(coords) == torch.Tensor:
            coords = coords.numpy().astype(int)
        coords = np.round(coords).astype(int)
        boundary = np.zeros((self.num_enface_scans, coords.shape[-1]))
        for bound in self.boundary_classes:
            boundary[coords[bound], np.arange(boundary.shape[1])] = bound + 1
        return boundary
    
    def __call__(self, results):
        if 'gt_surface' in results:
            results['gt_boundary'] = self.coord2boundary(results['gt_surface'])
        return results
    
from monai.transforms import Compose, EnsureChannelFirstd, RepeatChanneld, Transposed, Lambdad
class CoordsToSurface(object):
    """CoordsToSurface
    
    Takes a 1d boundary and expands it to a 2d surface.
    """
    def __init__(self, image_height):
        self.image_height = image_height
        self.transform = Compose([
            EnsureChannelFirstd(channel_dim="no_channel", keys=['gt_surface']), 
            RepeatChanneld(repeats=image_height, keys=['gt_surface']), 
            Transposed(indices=(1, 0, 2), keys=['gt_surface'])
            ])
        
    def __call__(self, results):
        if 'gt_surface' in results:
            #print(results)
            results = self.transform(results)
        # todo: check that all the items are there. 
        #print('gt surface shape:', results['gt_surface'].shape)
        #print('img shape:', results['img'].shape)
        return results                 

class SurfaceToCoords(object):
    """SurfaceToCoords
    
    Takes a 2d surface and reduces it to a 1d boundary.
    """
    def __init__(self):
        self.transform = Compose([Transposed(indices=(1, 0, 2), keys=['gt_surface']),
                                  Lambdad(func=lambda x: x[:1], keys=['gt_surface'])])
        
    def __call__(self, results):
        if 'gt_surface' in results:
            results = self.transform(results)
        return results


class CoordsToSurface2D(object):
    """CoordsToSurface
    
    Takes a 1d boundary and expands it to a 2d pseudo-surface.
    """
    def __init__(self, image_height):
        self.image_height = image_height
        self.transform = Compose([
            EnsureChannelFirstd(channel_dim="no_channel", keys=['gt_surface']), 
            RepeatChanneld(repeats=image_height, keys=['gt_surface']), 
            Transposed(indices=(1, 0, 2, 3), keys=['gt_surface'])
            ])
        
    def __call__(self, results):
        if 'gt_surface' in results:
            results = self.transform(results)
        return results                 

class SurfaceToCoords2D(object):
    """SurfaceToCoords

    Takes a 3d pseudo-surface and reduces it to a 2d boundary.
    """
    def __init__(self):
        self.transform = Compose([Transposed(indices=(1, 0, 2, 3), keys=['gt_surface']),
                                  Lambdad(func=lambda x: x[:1], keys=['gt_surface'])])

    def __call__(self, results):
        if 'gt_surface' in results:
            results = self.transform(results)
        return results


class CropMultipleViewsd():
    """Produces N global crops of size (H1, W1) and M local crops of size (H2, W2) per global crop.

    All crops are required to fully contain the retina, i.e. for every column x in the crop:
        0 <= gt_surface[0, x]  and  gt_surface[-1, x] < crop_height
    after adjusting surface coordinates relative to the crop's y_start.

    Local crops are additionally required to be fully spatially contained within their parent
    global crop.

    Args:
        keys (list[str]): Image (and optional segmentation) keys to crop from ``data``.
            ``'gt_surface'`` is handled separately and does not need to be listed.
        source_key (str): Key used to read image shape (usually ``'img'``).
        n_global_crops (int): Number of global crops to produce.
        m_local_crops (int): Number of local crops to produce per global crop.
        global_crop_size (tuple[int,int]): (H1, W1) spatial size of global crops.
        local_crop_size (tuple[int,int]): (H2, W2) spatial size of local crops.
            Must satisfy H2 <= H1 and W2 <= W1.

    Returns a dict that augments the input ``data`` with two extra keys:
        ``'global_crops'``: list of N dicts, each containing
            - ``'img'``: cropped array of shape (..., H1, W1)
            - ``'gt_surface'``: surface array with y-coordinates relative to the crop
            - ``'y_start'``, ``'x_start'``: top-left corner in the original image
            - any additional keys listed in ``keys``
        ``'local_crops'``: list of N*M dicts with the same fields plus
            - ``'global_crop_idx'``: index into ``global_crops`` that this crop was drawn from
    """

    def __init__(self, keys, source_key, n_global_crops, m_local_crops,
                 global_crop_size, local_crop_size):
        assert len(global_crop_size) == 2 and len(local_crop_size) == 2
        H1, W1 = global_crop_size
        H2, W2 = local_crop_size
        assert H2 <= H1 and W2 <= W1, \
            f"Local crop size ({H2},{W2}) must fit inside global crop size ({H1},{W1})."
        self.keys = keys
        self.source_key = source_key
        self.n = n_global_crops
        self.m = m_local_crops
        self.global_size = global_crop_size  # (H1, W1)
        self.local_size = local_crop_size    # (H2, W2)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _retina_limits(gt_surface, x0, x1):
        """Return (ymin, ymax) of the retina within column range [x0, x1).

        ymin is floored (conservative: crop top must be at or above this),
        ymax is ceiled  (conservative: crop bottom must be below this).
        """
        col_slice = gt_surface[:, x0:x1]
        ymin = int(np.floor(col_slice[0].min().item()))
        ymax = int(np.ceil(col_slice[-1].max().item()))
        return ymin, ymax

    @staticmethod
    def _sample_y_start(ymin, ymax, crop_h, y_lo, y_hi):
        """Sample y_start in [y_lo, y_hi - crop_h] such that the retina
        (spanning [ymin, ymax] in original coords) is fully inside the crop.

        Constraints (in original-image coordinates):
            y_start <= ymin          (top surface inside crop)
            y_start + crop_h > ymax  (bottom surface inside crop)
            y_lo <= y_start          (crop inside allowed vertical range)
            y_start + crop_h <= y_hi (crop inside allowed vertical range)

        Falls back to centring the retina inside the allowed window when the
        feasible set is empty (e.g. the retina is taller than crop_h).
        """
        lo = max(y_lo, ymax - crop_h + 1)  # y_start + crop_h > ymax  => y_start > ymax - crop_h
        hi = min(y_hi - crop_h, ymin)       # y_start <= ymin
        if lo > hi:
            # Retina taller than crop or conflicting bounds – centre as best effort
            center = (ymin + ymax) // 2
            y_start = np.clip(center - crop_h // 2, y_lo, y_hi - crop_h)
            return int(y_start)
        return int(np.random.randint(lo, hi + 1))

    @staticmethod
    def _crop_surface(gt_surface, y_start, x0, x1):
        """Return gt_surface columns [x0, x1) with y-coords relative to y_start."""
        if gt_surface is None:
            return None
        s = gt_surface[:, x0:x1]
        if isinstance(s, np.ndarray):
            s = s.copy()
        else:
            s = s.clone()
        s = s - y_start
        return s

    def _crop_keys(self, data, y0, y1, x0, x1):
        """Crop all listed keys (except gt_surface) and return a partial dict."""
        out = {}
        for k in self.keys:
            if k == 'gt_surface':
                continue
            if k in data:
                out[k] = data[k][..., y0:y1, x0:x1]
        return out

    # ------------------------------------------------------------------
    # main
    # ------------------------------------------------------------------

    def __call__(self, data):
        image = data[self.source_key]
        image_height, image_width = image.shape[-2], image.shape[-1]
        H1, W1 = self.global_size
        H2, W2 = self.local_size
        gt_surface = data.get('gt_surface', None)

        global_crops = []
        local_crops = []

        for i in range(self.n):
            # ---- global crop x ----------------------------------------
            gx0 = int(np.random.randint(0, max(1, image_width - W1 + 1)))
            gx1 = gx0 + W1

            # ---- retina limits for global x range ---------------------
            if gt_surface is not None:
                gymin, gymax = self._retina_limits(gt_surface, gx0, gx1)
            else:
                gymin, gymax = 0, image_height - 1

            # ---- global crop y: retina fully contained, within image --
            gy0 = self._sample_y_start(gymin, gymax, H1, 0, image_height)
            gy1 = gy0 + H1

            global_crop = {
                'img': image[..., gy0:gy1, gx0:gx1],
                'gt_surface': self._crop_surface(gt_surface, gy0, gx0, gx1),
                'y_start': gy0,
                'x_start': gx0,
            }
            global_crop.update(self._crop_keys(data, gy0, gy1, gx0, gx1))
            global_crops.append(global_crop)

            # ---- M local crops for this global crop -------------------
            for _ in range(self.m):
                # local x: within global x range
                lx0 = gx0 + int(np.random.randint(0, max(1, W1 - W2 + 1)))
                lx1 = lx0 + W2

                # retina limits for local x range (original coords)
                if gt_surface is not None:
                    lymin, lymax = self._retina_limits(gt_surface, lx0, lx1)
                else:
                    lymin, lymax = 0, image_height - 1

                # local y: retina fully contained AND within global crop
                ly0 = self._sample_y_start(lymin, lymax, H2, gy0, gy1)
                ly1 = ly0 + H2

                local_crop = {
                    'img': image[..., ly0:ly1, lx0:lx1],
                    'gt_surface': self._crop_surface(gt_surface, ly0, lx0, lx1),
                    'y_start': ly0,
                    'x_start': lx0,
                    'global_crop_idx': i,
                }
                local_crop.update(self._crop_keys(data, ly0, ly1, lx0, lx1))
                local_crops.append(local_crop)

        result = dict(data)
        result['global_crops'] = global_crops
        result['local_crops'] = local_crops
        return result


class FlattenStudentTeacherCropsd:
    """Converts CropMultipleViewsd output (1 global, 1 local crop) into a flat dict.

    Naming keeps backward compatibility: 'img' remains the image fed to the student
    (the smaller local crop); the teacher receives a separate 'img_teacher' key.

    After this transform the data dict contains:
      'img'            – local crop  (student input, shape C×H2×W2)
      'img_teacher'    – global crop (teacher input, shape C×H1×W1)
      'gt_surface'     – boundary coords relative to the *student* crop (for supervised loss)
      'gt_semantic_seg'– segmentation of the *student* crop
      'local_dy'       – row offset of the local-crop top-left inside the global crop (int)
      'local_dx'       – col offset of the local-crop top-left inside the global crop (int)
    All non-spatial metadata (filename, stats, …) passes through unchanged.
    """

    def __init__(self, keys):
        self.keys = list(keys)

    def __call__(self, data):
        gc = data['global_crops'][0]
        lc = data['local_crops'][0]

        # Keep only metadata; original spatial arrays and nested crop lists are replaced below.
        drop = set(self.keys) | {'global_crops', 'local_crops', 'borders_cropped'}
        result = {k: v for k, v in data.items() if k not in drop}

        # Student sees the smaller local crop via the canonical 'img' key.
        result['img'] = lc['img']

        # Teacher sees the larger global crop via a dedicated key.
        result['img_teacher'] = gc['img']

        # Ground-truth for supervised losses is always relative to the student (local) crop.
        if lc.get('gt_surface') is not None:
            result['gt_surface'] = lc['gt_surface']
        if 'gt_semantic_seg' in lc:
            result['gt_semantic_seg'] = lc['gt_semantic_seg']

        # Any remaining pipeline keys (e.g. gt_boundary) come from the local crop.
        for k in self.keys:
            if k in ('img', 'gt_surface', 'gt_semantic_seg', 'gt_fluids'):
                continue
            if k in lc:
                result[k] = lc[k]

        # Pixel offsets needed in the training step to spatially align teacher logits
        # (produced at H1×W1 resolution) with the student's H2×W2 field of view.
        result['local_dy'] = int(lc['y_start'] - gc['y_start'])
        result['local_dx'] = int(lc['x_start'] - gc['x_start'])

        return result


class RandSpeckleGPUd():
    """GPU-native *multiplicative* speckle: ``x * (1 + std * N(0,1))``.

    Speckle in OCT is multiplicative, so this is the correct model and is distinct from the
    additive Gaussian above (two additive Gaussians would just compose into a single larger
    one). Used only for ``strength='device'``.
    """
    def __init__(self, keys, std, prob=1.0):
        self.keys, self.std, self.prob = keys, float(std), float(prob)

    def __call__(self, data):
        data = dict(data)
        if self.prob < 1.0 and float(torch.rand(())) >= self.prob:
            return data
        for k in self.keys:
            x = data[k]
            if torch.is_tensor(x):
                data[k] = x * (1.0 + torch.randn_like(x) * self.std)
            else:
                data[k] = x * (1.0 + np.random.normal(0.0, self.std, x.shape).astype(x.dtype, copy=False))
        return data
