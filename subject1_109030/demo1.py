from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from bm4d import bm4d

from rician1 import add_rician_noise


NOISE_LEVELS = [3, 6, 9]   # % of reference intensity
RUN_BM4D = True            
CROP = True                


here = Path(__file__).resolve().parent
img = nib.load(here / "mch_asy_10930_lsq6.mnc")
img = nib.as_closest_canonical(img)
clean = np.clip(img.get_fdata(dtype=np.float32), 0, None)

if CROP:
    cx, cy, cz = (s // 2 for s in clean.shape)
    clean = clean[cx - 45:cx + 45, cy - 50:cy + 50, cz - 45:cz + 45]

vmax = np.percentile(clean, 99.9)
mid = clean.shape[2] // 2


def psnr(ref, test):
    mse = np.mean((ref - test) ** 2)
    return 10 * np.log10(vmax ** 2 / mse)


rows = [("Clean", clean)]
for level in NOISE_LEVELS:
    noisy, sigma = add_rician_noise(clean, level)
    rows.append((f"Noisy {level}%\nPSNR {psnr(clean, noisy):.1f} dB", noisy))
    if RUN_BM4D:
        print(f"Running BM4D on {level}% noise (sigma={sigma:.1f}) ...")
        den = bm4d(noisy, sigma_psd=sigma).astype(np.float32)
        rows.append((f"BM4D {level}%\nPSNR {psnr(clean, den):.1f} dB", den))

n = len(rows)
cx, cy, cz = (s // 2 for s in clean.shape)
fig, axes = plt.subplots(3, n, figsize=(3 * n, 9))
for col, (title, vol) in enumerate(rows):
    views = [vol[cx, :, :], vol[:, cy, :], vol[:, :, cz]]  # sagittal, coronal, axial
    for row, v in enumerate(views):
        axes[row, col].imshow(v.T, cmap="gray", origin="lower", vmin=0, vmax=vmax)
        axes[row, col].axis("off")
    axes[0, col].set_title(title, fontsize=9)
fig.tight_layout()
fig.savefig(here / "comparison.png", dpi=150)
plt.show()