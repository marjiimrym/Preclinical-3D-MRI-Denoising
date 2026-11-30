import numpy as np


def add_rician_noise(volume, level_percent, reference=None, seed=0):
    if reference is None:
        reference = np.percentile(volume, 99.9)
    sigma = level_percent / 100.0 * reference

    rng = np.random.default_rng(seed)
    real = volume + rng.normal(0, sigma, volume.shape)
    imag = rng.normal(0, sigma, volume.shape)
    noisy = np.sqrt(real ** 2 + imag ** 2)  # magnitude -> Rician distributed
    return noisy.astype(np.float32), sigma