import itertools
import warnings
from typing import Tuple, Any, List, Optional
from contextlib import contextmanager
import time

import numpy as np
import numpy.typing as npt

from ._tensor_backend import TensorBackend, create_tensor_backend
    
# Assuming _typing_utils are (or are compatible with):
# Float = float
# Int = int
# FloatArray = npt.NDArray[np.float_] 
# IntArray = npt.NDArray[np.int_]   
# NumArray = npt.NDArray[Any]       

from ._typing_utils import Float
from ._typing_utils import FloatArray
from ._typing_utils import Int
from ._typing_utils import IntArray
from ._typing_utils import NumArray

# Constants for GPU memory management
MAX_ARRAY_SIZE_GB = 2 # Maximum single array size in GB

# Global tensor backend - will be set when first used
_tensor_backend: Optional[TensorBackend] = None

def get_tensor_backend(engine: Optional[str] = None) -> TensorBackend:
    """Get or create tensor backend."""
    global _tensor_backend
    if _tensor_backend is None:
        _tensor_backend = create_tensor_backend(engine)
    return _tensor_backend

@contextmanager
def managed_gpu_memory(backend: Optional[TensorBackend] = None):
    """Context manager for GPU memory management."""
    if backend is None:
        backend = get_tensor_backend()
        
    try:
        yield backend
    finally:
        backend.cleanup_memory()

def validate_image_pair(image1: NumArray, image2: NumArray) -> None:
    """Validate a pair of images for translation computation.
    
    Args:
        image1: First image
        image2: Second image
        
    Raises:
        ValueError: If images are invalid or incompatible
    """
    if image1.ndim != 2 or image2.ndim != 2:
        raise ValueError("Images must be 2-dimensional")
    if image1.shape != image2.shape:
        raise ValueError(f"Images must have same shape. Got {image1.shape} and {image2.shape}")
    if not np.isfinite(image1).all() or not np.isfinite(image2).all():
        raise ValueError("Images contain non-finite values")
    
    array_size_gb = image1.nbytes / (1024**3)
    if array_size_gb > MAX_ARRAY_SIZE_GB:
        warnings.warn(f"Large image detected ({array_size_gb:.1f} GB). Consider downsampling.")

def check_gpu_memory_available(required_memory_gb: float = 2.0, backend: Optional[TensorBackend] = None) -> bool:
    """Check if enough GPU memory is available."""
    if backend is None:
        backend = get_tensor_backend()
        
    if not backend.is_gpu:
        return True  # CPU always "available"
        
    if backend.name == 'cupy':
        try:
            import cupy as cp
            mempool = cp.get_default_memory_pool()
            free_memory = mempool.free_bytes() / (1024**3)
            return free_memory >= required_memory_gb
        except:
            return False
    elif backend.name == 'torch':
        try:
            import torch
            free_memory = torch.cuda.mem_get_info()[0] / (1024**3)
            return free_memory >= required_memory_gb
        except:
            return False
    return True

def pcm(image1: NumArray, image2: NumArray, backend: Optional[TensorBackend] = None) -> FloatArray:
    """Compute peak correlation matrix using tensor backend."""
    validate_image_pair(image1, image2)
    
    required_memory_gb = (image1.nbytes + image2.nbytes) * 4 / (1024**3)
    
    with managed_gpu_memory(backend) as be:
        try:
            if be.is_gpu and check_gpu_memory_available(required_memory_gb, be):
                # GPU computation
                image1_t = be.asarray(image1, dtype=np.float32)
                image2_t = be.asarray(image2, dtype=np.float32)

                F1_t = be.fft2(image1_t)
                del image1_t
                F2_t = be.fft2(image2_t)
                del image2_t
                
                FC_t = F1_t * be.conjugate(F2_t)
                del F1_t, F2_t
                
                FC_abs_t = be.abs(FC_t)
                FC_normalized_t = be.where(FC_abs_t > 0, FC_t / FC_abs_t, 0)
                del FC_t, FC_abs_t

                result_t = be.ifft2(FC_normalized_t).real
                del FC_normalized_t
                
                result = be.asnumpy(result_t)
                del result_t
                return result.astype(np.float32)
            else:
                # CPU fallback
                F1 = np.fft.fft2(image1)
                F2 = np.fft.fft2(image2)
                FC = F1 * np.conjugate(F2)
                
                FC_abs = np.abs(FC)
                FC_normalized = np.where(FC_abs > 0, FC / FC_abs, 0)

                result = np.fft.ifft2(FC_normalized).real.astype(np.float32)
                return result
            
        except Exception as e:
            be.cleanup_memory()
            if be.is_gpu:
                raise RuntimeError(f"GPU computation failed: {e}")
            else:
                raise RuntimeError(f"CPU computation failed: {e}")

def multi_peak_max(PCM: FloatArray, backend: Optional[TensorBackend] = None) -> Tuple[IntArray, IntArray, FloatArray]:
    """Find the first to n th largest peaks in PCM."""
    be = backend or get_tensor_backend()
    
    if be.is_gpu:
        PCM_t = be.asarray(PCM)
        flat_sorted_indices = be.argsort(PCM_t.ravel())
        row_t, col_t = be.unravel_index(flat_sorted_indices, PCM_t.shape)
        
        row_rev_t = row_t[::-1]
        col_rev_t = col_t[::-1]

        vals_t = PCM_t[be.asnumpy(row_rev_t), be.asnumpy(col_rev_t)]

        return be.asnumpy(row_rev_t), be.asnumpy(col_rev_t), be.asnumpy(vals_t)
    else:
        flat_sorted_indices = np.argsort(PCM.ravel())
        row, col = np.unravel_index(flat_sorted_indices, PCM.shape)
        
        row_rev = row[::-1]
        col_rev = col[::-1]

        vals = PCM[row_rev, col_rev]
        
        return row_rev, col_rev, vals

def ncc(image1: np.ndarray, image2: np.ndarray, backend: Optional[TensorBackend] = None) -> float:
    """Compute normalized cross-correlation between two images."""
    if image1.size == 0 or image2.size == 0:
        return float('-inf')
        
    if image1.shape != image2.shape:
        return float('-inf')
        
    if image1.size < 100:
        return float('-inf')
        
    be = backend or get_tensor_backend()
    
    try:
        if be.is_gpu:
            image1_t = be.asarray(image1)
            image2_t = be.asarray(image2)
            
            # Normalize images
            image1_norm = image1_t - be.mean(image1_t)
            image2_norm = image2_t - be.mean(image2_t)
            
            # Compute correlation
            numerator = be.sum(image1_norm * image2_norm)
            denominator = be.sqrt(be.sum(image1_norm**2) * be.sum(image2_norm**2))
            
            # Handle potential division by zero
            if be.asnumpy(denominator) == 0:
                return float('-inf')
                
            return float(be.asnumpy(numerator / denominator))
        else:
            # CPU fallback
            image1_norm = image1 - np.mean(image1)
            image2_norm = image2 - np.mean(image2)
            
            numerator = np.sum(image1_norm * image2_norm)
            denominator = np.sqrt(np.sum(image1_norm**2) * np.sum(image2_norm**2))
            
            if denominator == 0:
                return float('-inf')
                
            return float(numerator / denominator)
    except Exception as e:
        warnings.warn(f"NCC computation failed: {e}")
        return float('-inf')

def extract_overlap_subregion(image: NumArray, y: Int, x: Int) -> NumArray:
    """Extract the overlapping subregion of the image."""
    sizeY = image.shape[0]
    sizeX = image.shape[1]
    assert (abs(y) < sizeY) and (abs(x) < sizeX)
    
    xstart = int(max(0, min(y, sizeY))) 
    xend = int(max(0, min(y + sizeY, sizeY)))
    ystart = int(max(0, min(x, sizeX)))
    yend = int(max(0, min(x + sizeX, sizeX)))
    return image[xstart:xend, ystart:yend]

def interpret_translation(
    image1: NumArray,
    image2: npt.NDArray,
    yins: IntArray,
    xins: IntArray,
    ymin: Int,
    ymax: Int,
    xmin: Int,
    xmax: Int,
    n: Int = 2,
    backend: Optional[TensorBackend] = None
) -> Tuple[float, int, int]:
    """Interpret the translation to find the translation with highest ncc."""
    be = backend or get_tensor_backend()
    
    image1_t = be.asarray(image1)
    image2_t = be.asarray(image2)
    yins_t = be.asarray(yins)
    xins_t = be.asarray(xins)

    assert image1_t.ndim == 2 if hasattr(image1_t, 'ndim') else len(image1_t.shape) == 2
    assert image2_t.ndim == 2 if hasattr(image2_t, 'ndim') else len(image2_t.shape) == 2
    assert image1_t.shape == image2_t.shape

    sizeY = image1_t.shape[0]
    sizeX = image1_t.shape[1]

    if yins_t.size > 0:
        assert be.all(0 <= yins_t) and be.all(yins_t < sizeY)
    if xins_t.size > 0:
        assert be.all(0 <= xins_t) and be.all(xins_t < sizeX)

    _ncc = -float('inf')
    y_best = 0
    x_best = 0

    if yins_t.size == 0:
        return _ncc, y_best, x_best

    # Calculate magnitude arrays
    ymags0_full_t = yins_t
    ymags1_full_t = sizeY - yins_t
    ymags1_full_t = be.where(ymags0_full_t == 0, 0, ymags1_full_t)
    ymagss_full_t = [ymags0_full_t, ymags1_full_t]

    xmags0_full_t = xins_t
    xmags1_full_t = sizeX - xins_t
    xmags1_full_t = be.where(xmags0_full_t == 0, 0, xmags1_full_t)
    xmagss_full_t = [xmags0_full_t, xmags1_full_t]
    
    # Compute valid indices
    valid_ind_t = be.zeros(yins_t.shape, dtype=bool)
    signs = [-1, +1]

    for ymags_item_t in ymagss_full_t:
        for xmags_item_t in xmagss_full_t:
            for ysign_val in signs:
                yvals_t = ymags_item_t * ysign_val
                for xsign_val in signs:
                    xvals_t = xmags_item_t * xsign_val
                    current_combination_valid_t = \
                        (ymin <= yvals_t) & (yvals_t <= ymax) & \
                        (xmin <= xvals_t) & (xvals_t <= xmax)
                    valid_ind_t = valid_ind_t | current_combination_valid_t
    
    if not be.any(valid_ind_t):
        return _ncc, y_best, x_best

    # Convert to numpy for indexing logic
    valid_ind_np = be.asnumpy(valid_ind_t)
    true_indices_in_valid_ind = np.where(valid_ind_np)[0]
    
    num_to_take = min(int(n), len(true_indices_in_valid_ind))

    if num_to_take == 0:
        return _ncc, y_best, x_best

    indices_of_interest = true_indices_in_valid_ind[:num_to_take]
    indices_of_interest_t = be.asarray(indices_of_interest)

    # Subset to peaks of interest
    yins_np = be.asnumpy(yins_t)
    xins_np = be.asnumpy(xins_t)
    yins_subset_np = yins_np[indices_of_interest]
    xins_subset_np = xins_np[indices_of_interest]
    
    yins_subset_t = be.asarray(yins_subset_np)
    xins_subset_t = be.asarray(xins_subset_np)

    # Recalculate magnitude arrays for subset
    ymags0_subset_t = yins_subset_t
    ymags1_subset_t = sizeY - yins_subset_t
    if yins_subset_t.size > 0:
        ymags1_subset_t = be.where(ymags0_subset_t == 0, 0, ymags1_subset_t)
    ymagss_subset_t = [ymags0_subset_t, ymags1_subset_t]
    
    xmags0_subset_t = xins_subset_t
    xmags1_subset_t = sizeX - xins_subset_t
    if xins_subset_t.size > 0:
        xmags1_subset_t = be.where(xmags0_subset_t == 0, 0, xmags1_subset_t)
    xmagss_subset_t = [xmags0_subset_t, xmags1_subset_t]

    # Generate candidate positions for subset  
    _poss_list_final = []
    
    for ymags_item_subset_t in ymagss_subset_t:
        for xmags_item_subset_t in xmagss_subset_t:
            for ysign_val in signs:
                yvals_subset_t = ymags_item_subset_t * ysign_val
                for xsign_val in signs:
                    xvals_subset_t = xmags_item_subset_t * xsign_val
                    _poss_list_final.append([yvals_subset_t, xvals_subset_t])
    
    # Convert to host arrays for iteration
    if not _poss_list_final or yins_subset_t.size == 0:
        iterable_candidates_host = []
    else:
        poss_final_t = be.asarray(_poss_list_final)
        if be.is_gpu:
            poss_final_moved = be.moveaxis(poss_final_t, -1, 0)
            iterable_candidates_host = be.asnumpy(poss_final_moved)
        else:
            iterable_candidates_host = np.moveaxis(be.asnumpy(poss_final_t), -1, 0)

    # Evaluate candidates
    for pos_item_host in iterable_candidates_host:
        for yval_scalar, xval_scalar in pos_item_host:
            yval_int = int(yval_scalar)
            xval_int = int(xval_scalar)

            if (ymin <= yval_int) and (yval_int <= ymax) and (xmin <= xval_int) and (xval_int <= xmax):
                subI1_t = extract_overlap_subregion(image1_t, yval_int, xval_int)
                subI2_t = extract_overlap_subregion(image2_t, -yval_int, -xval_int)
                
                # Convert to numpy for ncc if needed
                if be.is_gpu:
                    subI1_np = be.asnumpy(subI1_t)
                    subI2_np = be.asnumpy(subI2_t)
                else:
                    subI1_np = subI1_t
                    subI2_np = subI2_t
                
                ncc_val = ncc(subI1_np, subI2_np, backend=be)
                if ncc_val > _ncc:
                    _ncc = ncc_val
                    y_best = yval_int
                    x_best = xval_int
    
    return _ncc, y_best, x_best
