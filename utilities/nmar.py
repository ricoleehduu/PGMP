
import torch
import torch.nn as nn
import numpy as np
import scipy.interpolate
import odl
from odl.contrib import torch as odl_torch
from utilities.geometry import build_gemotry

class NMARAlgorithm:
    def __init__(self, device='cuda'):
        self.device = device
        
        # Initialize ODL geometry and operators
        # We reuse the build_gemotry from utilities
        self.ray_trafo = build_gemotry()
        if self.ray_trafo is None:
            raise RuntimeError("Failed to initialize ODL geometry. NMAR cannot proceed.")
            
        self.FP = odl_torch.OperatorModule(self.ray_trafo).to(device)
        
        # Calculate scaling factor for FBP
        # DuDoNetpp uses frequency_scaling=1.0 and filter_type='Ram-Lak'
        self.fbp_op = odl.tomo.fbp_op(self.ray_trafo, filter_type='Ram-Lak', frequency_scaling=1.0)
        self.FBP = odl_torch.OperatorModule(self.fbp_op).to(device)

    def process(self, ma_img, prior_img, metal_mask):
        """
        Apply NMAR algorithm.
        
        Args:
            ma_img (torch.Tensor): Metal-corrupted image [1, 1, H, W]
            prior_img (torch.Tensor): Prior image (LI or Seg) [1, 1, H, W]
            metal_mask (torch.Tensor): Metal mask [1, 1, H, W] (1 for metal, 0 for background)
            
        Returns:
            torch.Tensor: Corrected image [1, 1, H, W]
        """
        # Ensure inputs are on correct device
        ma_img = ma_img.to(self.device).float()
        prior_img = prior_img.to(self.device).float()
        metal_mask = metal_mask.to(self.device).float()
        
        # 1. Forward Projection to Sinogram Domain
        # ODL FP expects [B, C, H, W]
        S_ma = self.FP(ma_img)
        S_prior = self.FP(prior_img)
        
        # Trace of metal mask (Binary Sinogram Mask)
        # Any ray passing through metal is affected. 
        # FP gives 'thickness' of metal. If > 0, it's affected.
        S_mask = self.FP(metal_mask)
        S_mask_bin = (S_mask > 0).float()
        
        # 2. Normalization
        # Add epsilon to avoid division by zero
        eps = 1e-6
        S_norm = S_ma / (S_prior + eps)
        
        # 3. Interpolation
        # We need to interpolate S_norm within the regions where S_mask_bin is 1.
        # This is typically done row-by-row (view-by-view) or column-by-column?
        # Usually interpolation is along detector channels (horizontal in typical sinogram display).
        
        S_norm_np = S_norm.detach().cpu().numpy().squeeze()     # [Angle, Det] or [Det, Angle]?
        S_mask_np = S_mask_bin.detach().cpu().numpy().squeeze()
        
        S_interp_np = np.copy(S_norm_np)
        
        # Iterate over projection views (angles)
        # Dimensions check: ODL FanBeam usually (Angle, Detector)
        # Check shape to be sure. Param nu_h=640, nProj=640. 
        # If shape is [640, 640], we assume axis 0 is angle (views), axis 1 is detector.
        
        H, W = S_norm_np.shape
        
        for i in range(H): # Iterate over views
            row_data = S_norm_np[i, :]
            row_mask = S_mask_np[i, :] > 0.5 # boolean
            
            # If there are metal pixels in this view
            if np.any(row_mask):
                # Indices for bad pixels
                bad_indices = np.where(row_mask)[0]
                # Indices for good pixels (known values)
                good_indices = np.where(~row_mask)[0]
                
                if len(good_indices) < 2:
                    continue # Cannot interpolate if mostly metal
                    
                # Standard Linear Interpolation
                # For robust NMAR, we usually fill gaps using nearby valid data
                interp_func = scipy.interpolate.interp1d(
                    good_indices, row_data[good_indices], 
                    kind='linear', fill_value="extrapolate", bounds_error=False
                )
                
                # Fill bad pixels
                S_interp_np[i, bad_indices] = interp_func(bad_indices)
                
        S_interp = torch.from_numpy(S_interp_np).to(self.device).unsqueeze(0).unsqueeze(0).float()
        
        # 4. Denormalization
        S_corr = S_interp * S_prior
        
        # 5. Reconstruction (FBP)
        I_nmar = self.FBP(S_corr)
        
        return I_nmar

if __name__ == "__main__":
    # Simple test logic
    print("Testing NMARAlgorithm init...")
    try:
        nmar = NMARAlgorithm(device='cpu')
        print("NMARAlgorithm initialized successfully.")
    except Exception as e:
        print(f"Initialization failed: {e}")
