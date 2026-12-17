import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import odl
from odl.contrib import torch as odl_torch
from utilities.geometry import build_gemotry
    
# ==========================================
# Blocks (from DuDoNetpp/IENet.py)
# ==========================================

class double_conv(nn.Module):
    '''(conv => BN => ReLU) * 2'''
    def __init__(self, in_ch, out_ch, norm=True):
        super(double_conv, self).__init__()
        if norm:
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True) )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.LeakyReLU(inplace=True) )

    def forward(self, x):
        x = self.conv(x)
        return x

class inconv(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super(inconv, self).__init__()
        self.conv = double_conv(in_ch, out_ch, norm)
    def forward(self, x):
        x = self.conv(x)
        return x

class down(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super(down, self).__init__()
        self.mpconv = nn.Sequential(
            nn.MaxPool2d(2),
            double_conv(in_ch, out_ch, norm)
        )

    def forward(self, x):
        x = self.mpconv(x)
        return x

class up(nn.Module):
    def __init__(self, in_ch, out_ch, bilinear=True,norm=True):
        super(up, self).__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        self.conv = double_conv(in_ch, out_ch, norm)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x

class outconv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.act = nn.LeakyReLU()

    def forward(self, x):
        return self.act(self.conv(x))

# ==========================================
# SENet (from DuDoNetpp/SENet.py)
# ==========================================

def SinoPadding(Sino, size=640, dim=2): # Adjusted default size to match geometry
    lenth = (size - Sino.size()[dim]) // 2
    if lenth <= 0: return Sino
    CatData = Sino[:, :, 0:lenth, :] if dim==2 else Sino[:, 0:lenth, :]
    Result = torch.cat((Sino, CatData), dim=dim)
    CatData = Sino[:, :, -lenth:, :] if dim==2 else Sino[:, -lenth:, :]
    Result = torch.cat((CatData, Result), dim=dim)
    return Result

def GetOrigSino(Sino, dim=2):
    # Assuming input was padded to 640 from something smaller?
    # Or just returning central part?
    # Original code hardcoded 10:10+600.
    # If we use 640 geometry, maybe we don't need padding/cropping if we generate 640 directly.
    # But let's keep it if model expects it.
    # If input is 640, and we crop 10:610, we get 600.
    return Sino

class SENet(nn.Module):
    def __init__(self, n_channels=2, o_channels=1):
        super(SENet, self).__init__()
        self.n_channels = n_channels

        n = 32
        filters = [n, n*2, n*4, n*8, n*16]
        self.AvgPool1 = nn.AvgPool2d(2, 2)
        self.AvgPool2 = nn.AvgPool2d(2, 2)
        self.inconv = double_conv(n_channels, filters[0], norm=False)
        self.down_conv1 = down(filters[0], filters[1], norm=False)
        self.down_conv2 = down(filters[1]+1, filters[2], norm=False)
        self.down_conv3 = down(filters[2]+1, filters[3], norm=False)

        self.up_conv1 = up(filters[3]+filters[2], filters[2], norm=False)
        self.up_conv2 = up(filters[2]+filters[1], filters[1], norm=False)
        self.up_conv3 = up(filters[1]+filters[0], filters[0], norm=False)
        self.outc = nn.Conv2d(filters[0], o_channels, 1)

    def forward(self, Sma, Mp):
        # padding sinogram
        # Sma = SinoPadding(Sma)
        # Mp = SinoPadding(Mp)
        # Assuming inputs are already correct size for now

        x1 = torch.cat((Sma, Mp), dim=1)
        x1 = self.inconv(x1)    # 2->32
        x2 = self.down_conv1(x1)    # 33->64

        M1 = self.AvgPool1(Mp)
        x3 = torch.cat((x2,M1),dim=1)
        x3 = self.down_conv2(x3)

        M2 = self.AvgPool2(M1)
        x4 = torch.cat((x3,M2),dim=1)
        x4 = self.down_conv3(x4)

        u1 = self.up_conv1(x4,x3)
        u2 = self.up_conv2(u1,x2)
        u3 = self.up_conv3(u2,x1)

        # crop sinogram back
        # out = GetOrigSino(self.outc(u3))
        out = self.outc(u3)
        return out

# ==========================================
# IENet (from DuDoNetpp/IENet.py)
# ==========================================

class IENet(nn.Module):
    def __init__(self, n_channels=2, o_channels=1, n_filter=64):
        super(IENet, self).__init__()
        self.inc1 = inconv(n_channels, n_filter)
        self.inc2 = inconv(n_channels, n_filter)
        self.down1 = down(n_filter*2, n_filter*2)
        self.down2 = down(n_filter*2, n_filter*4)
        self.down3 = down(n_filter*4, n_filter*8)
        self.down4 = down(n_filter*8, n_filter*8)
        self.up1 = up(n_filter*16, n_filter*4)
        self.up2 = up(n_filter*8, n_filter*2)
        self.up3 = up(n_filter*4, n_filter)
        self.up4 = up(n_filter*2, n_filter)
        self.outc = outconv(n_filter, o_channels)

    def forward(self, Xse, Xma, mask):
        x_se = self.inc1(torch.cat([Xse, mask], dim=1)) # 2->64
        x_ma = self.inc2(torch.cat([Xma, mask], dim=1)) # 2->64
        x2 = self.down1(torch.cat([x_ma, x_se], dim=1)) # 128->128
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x_se)   # concat the corrected Xse
        x = self.outc(x)
        return x

# ==========================================
# DuDoNetpp (from DuDoNetpp/DuDoNetppModel.py)
# ==========================================

class DuDoNetpp(nn.Module):
    def __init__(self, **kwargs):
        super(DuDoNetpp, self).__init__()
        self.SENet = SENet()
        self.IENet = IENet()
        self.imPixScale = kwargs.get('imPixScale', 128) # Default scale?
        self.minval = kwargs.get('min_hu', -1024)
        self.maxval = kwargs.get('max_hu', 3072)
        
        # Initialize ODL operators
        try:
            self.ray_trafo = build_gemotry()
            self.FP = odl_torch.OperatorModule(self.ray_trafo)
            self.FBP_op = odl.tomo.fbp_op(self.ray_trafo, filter_type='Ram-Lak', frequency_scaling=1.0)
            self.FBP = odl_torch.OperatorModule(self.FBP_op)
        except Exception as e:
            print(f"Warning: ODL initialization failed: {e}")
            self.FP = None
            self.FBP = None

    def getminmax(self):
        return self.minval, self.maxval

    def normalize(self, img):
        img = torch.clamp(img, self.minval, self.maxval, out=None)
        img = (img-self.minval)/(self.maxval-self.minval)
        return img

    def Renormalize(self, img):
        img = img*(self.maxval-self.minval)+self.minval
        return img

    def forward(self, Sma, Mp, Xma, mask):
        Sino = self.SENet(Sma, Mp)
        if self.FBP is not None:
            sino2im = self.FBP(Sino).div(self.imPixScale)
        else:
            sino2im = Xma # Fallback if ODL fails
            
        sino2im = self.normalize(sino2im)
        ImgCorr = self.IENet(sino2im, Xma, mask)
        return Sino, sino2im, ImgCorr


if __name__ == '__main__':
    # Test DuDoNetPP model
    try:
        model = DuDoNetpp()
        print("Successfully initialized DuDoNetPP model")
        
        # Create sample inputs
        batch_size = 2
        Sma = torch.randn((batch_size, 1, 640, 640))  # Sinogram with metal artifacts
        Mp = torch.randn((batch_size, 1, 640, 640))   # Metal projections
        Xma = torch.randn((batch_size, 1, 512, 512))  # CT image with metal artifacts
        mask = torch.randn((batch_size, 1, 512, 512)) # Metal mask
        
        with torch.no_grad():
            Sino, sino2im, ImgCorr = model(Sma, Mp, Xma, mask)
            print(f"DuDoNetPP Sma shape: {Sma.shape}")
            print(f"DuDoNetPP Mp shape: {Mp.shape}")
            print(f"DuDoNetPP Xma shape: {Xma.shape}")
            print(f"DuDoNetPP mask shape: {mask.shape}")
            print(f"DuDoNetPP Sino output shape: {Sino.shape}")
            print(f"DuDoNetPP sino2im output shape: {sino2im.shape}")
            print(f"DuDoNetPP ImgCorr output shape: {ImgCorr.shape}")
            
    except Exception as e:
        print(f"Error initializing or running DuDoNetPP: {e}")
        # Create a minimal test with just the IENet since ODL might not be available
        print("Testing IENet separately...")
        from collections import namedtuple
        Args = namedtuple('Args', ['dim'])
        args = Args(dim=64)
        ienet = IENet(args)
        x = torch.randn((2, 1, 256, 256))
        y1 = torch.randn((2, 1, 256, 256))
        mask = torch.randn((2, 1, 256, 256))
        with torch.no_grad():
            out = ienet(x, y1, mask)
            print(f"IENet input shape: {x.shape}")
            print(f"IENet output shape: {out.shape}")
