# algorithms/metrics.py
import numpy as np
from skimage.metrics import structural_similarity as ssim
import math

def psnr(target, ref):
    # target, ref: numpy arrays [H,W,C] in range [0,1]
    mse = ((target - ref) ** 2).mean()
    if mse == 0:
        return float('inf')
    return 10 * math.log10(1.0 / mse)

def ssim_rgb(target, ref):
    # compute mean SSIM over channels (skimage works channel-wise)
    s = 0.0
    for ch in range(target.shape[2]):
        s += ssim(target[:,:,ch], ref[:,:,ch], data_range=1.0)
    return s / target.shape[2]

def ncc(a, b):
    # normalized cross-correlation (for watermark masks)
    a_mean = a.mean()
    b_mean = b.mean()
    num = ((a - a_mean) * (b - b_mean)).sum()
    den = ((a - a_mean)**2).sum()**0.5 * ((b - b_mean)**2).sum()**0.5
    return float(num / (den + 1e-8))