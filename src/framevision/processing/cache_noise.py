# Ours (noise-calibration experiments, Task 8.6+): inject temporally
# correlated per-joint noise into cached backbone predictions during STF
# training, to calibrate the effective input error toward the measured
# test-time level. White noise is trivially stripped by a temporal model, so
# an AR(1) process is used:  n_t = rho * n_{t-1} + sqrt(1-rho^2) * eps_t.
import numpy as np


class CacheNoiseAR1:
    """Adds AR(1) noise to sample["cache"][key].

    Args:
        sigma_mm: per-joint RMS 3D magnitude of the ADDED noise (mm).
        rho: AR(1) temporal correlation (per frame step).
        key: cache entry to perturb.
        joint_scale: optional per-joint relative scales (len J, mean ~1) —
            e.g. wrists noisier than hips, estimated from fold-vs-pilot
            residual statistics.
    """

    def __init__(self, sigma_mm: float = 20.0, rho: float = 0.9,
                 key: str = "joints_3D_cc", joint_scale=None):
        self.sigma = float(sigma_mm) / 1000.0
        self.rho = float(rho)
        self.key = key
        self.joint_scale = None if joint_scale is None else \
            np.asarray(joint_scale, dtype=np.float32)

    def __call__(self, sample):
        cache = sample.get("cache")
        if cache is None or self.key not in cache or self.sigma <= 0:
            return sample
        x = cache[self.key]                       # (T, V, J, 3)
        T = x.shape[0]
        # per-axis std so that E||n||_3D = sigma (3D RMS): sigma/sqrt(3)
        # (float(): np scalars are strong-typed under NEP50 and would
        # promote the whole cache to float64 -> Half/Double crash in 16-mixed)
        s = float(self.sigma / np.sqrt(3.0))
        eps = np.random.randn(T, *x.shape[1:]).astype(np.float32) * s
        n = np.empty_like(eps)
        n[0] = eps[0]
        c = np.sqrt(1.0 - self.rho ** 2)
        for t in range(1, T):
            n[t] = self.rho * n[t - 1] + c * eps[t]
        if self.joint_scale is not None:
            n *= self.joint_scale[None, None, :, None]
        cache[self.key] = (x + n).astype(np.float32)
        return sample
