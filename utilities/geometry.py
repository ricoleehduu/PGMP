"""
ODL Geometry Builder for CT Reconstruction

This module provides functionality to build ODL (Operator Discretization Library)
geometry for CT reconstruction tasks. It supports fan-beam geometry with customizable
parameters.

The default configuration uses:
- Image size: 416x416 pixels
- Projection angles: 640 views over 360 degrees
- Detector: 641 pixels
- Source-to-object distance (DSO): ~32.4 cm
- Detector-to-object distance (DDE): ~32.4 cm
"""

import odl
import numpy as np
import warnings


## 640geo Default Configuration
class initialization:
    """Default CT geometry initialization parameters for 640-view fan-beam CT."""
    
    def __init__(self):
        self.param = {}
        # 修改点 1: 调整分辨率。原逻辑旨在保持物理尺寸一致，直接用 0.03 配合 512 像素即可
        self.reso = 0.03  # Pixel resolution in cm (512 * 0.03 = 15.36 cm)

        # Image reconstruction space
        # 修改点 2: 将像素网格改为 512
        self.param['nx_h'] = 512  # Image width in pixels
        self.param['ny_h'] = 512  # Image height in pixels
        
        self.param['sx'] = self.param['nx_h'] * self.reso  # Image width in cm
        self.param['sy'] = self.param['ny_h'] * self.reso  # Image height in cm

        # Projection view angles
        self.param['startangle'] = 0
        self.param['endangle'] = 2 * np.pi  # Full 360-degree scan
        self.param['nProj'] = 640  # Number of projection views

        # Detector configuration
        # 注意：这里保持原样即可，sx/sy 物理尺寸没变，所以探测器尺寸也不需要变
        self.param['su'] = 2 * np.sqrt(self.param['sx']**2 + self.param['sy']**2)  # Detector width
        self.param['nu_h'] = 640  # Number of detector pixels
        self.param['dde'] = 1075 * self.reso  # Detector-to-origin distance (cm)
        self.param['dso'] = 1075 * self.reso  # Source-to-origin distance (cm)

        # CT value calibration
        self.param['u_water'] = 0.192  # Linear attenuation coefficient of water [1/cm]
def build_gemotry(param=None):
    """
    Build ODL fan-beam geometry for CT reconstruction.
    
    This function creates an ODL RayTransform operator that can be used for
    forward projection (FP) and filtered backprojection (FBP) in CT reconstruction.
    
    Args:
        param: Optional initialization object containing geometry parameters.
               If None, uses default 640-view configuration.
    
    Returns:
        odl.tomo.RayTransform: ODL operator for CT projection/reconstruction,
                               or None if ODL backend is not available.
    
    Notes:
        - Attempts to use 'astra_cuda' backend first for GPU acceleration
        - Falls back to default CPU backend if CUDA is not available
        - Returns None if no ODL backend is available (requires manual fallback)
    
    Example:
        >>> ray_trafo = build_gemotry()
        >>> if ray_trafo is not None:
        >>>     fbp_op = odl.tomo.fbp_op(ray_trafo)
        >>> else:
        >>>     # Use alternative projection/reconstruction method
        >>>     pass
    """
    # Use default initialization if no parameters provided
    if param is None:
        param = initialization()
    
    try:
        # Define reconstruction space (image domain)
        reco_space_h = odl.uniform_discr(
            min_pt=[-param.param['sx'] / 2.0, -param.param['sy'] / 2.0],
            max_pt=[param.param['sx'] / 2.0, param.param['sy'] / 2.0],
            shape=[param.param['nx_h'], param.param['ny_h']],
            dtype='float32')

        # Define angle partition (projection views)
        angle_partition = odl.uniform_partition(
            param.param['startangle'],
            param.param['endangle'],
            param.param['nProj'])

        # Define detector partition
        detector_partition_h = odl.uniform_partition(
            -param.param['su'] / 2.0,
            param.param['su'] / 2.0,
            param.param['nu_h'])

        # Create fan-beam geometry
        geometry_h = odl.tomo.FanBeamGeometry(
            angle_partition,
            detector_partition_h,
            src_radius=param.param['dso'],
            det_radius=param.param['dde'])

        # Try to create RayTransform with CUDA backend first
        try:
            ray_trafo_hh = odl.tomo.RayTransform(reco_space_h, geometry_h, impl='astra_cuda')
            warnings.warn("Using ODL CUDA backend (faster than CPU)")
            return ray_trafo_hh
        except (ValueError, RuntimeError) as e:
            warnings.warn(f"ODL CUDA backend not available ({e}), trying CPU backend")
            
            # Fallback to default (CPU) backend
            try:
                ray_trafo_hh = odl.tomo.RayTransform(reco_space_h, geometry_h)
                warnings.warn("Using ODL CPU backend (slower than CUDA)")
                return ray_trafo_hh
            except RuntimeError as e:
                warnings.warn(f"ODL CPU backend also failed ({e}), no ODL backend available")
                return None
                
    except Exception as e:
        warnings.warn(f"Failed to build ODL geometry: {e}")
        return None

if __name__ == "__main__":
    build_gemotry()