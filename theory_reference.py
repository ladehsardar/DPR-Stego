"""Numbers of the theoretical analysis (Section 3.5 of the paper).

    python theory_reference.py

1. Gaussian reference model (Proposition 3): for a measured bit accuracy, the
   inversion-error level sigma = tan(pi p), the information I(b; zhat) of the
   Gaussian model (column Gauss. of Table 2), the share of it reached by the
   calibrated readings, and the efficiency of the best linear metric.
2. Efficiency of the best linear metric over sigma = 0.10 ... 1.25 (at least
   99.8 percent of I(b; zhat)).
3. Contraction coefficients c_t of the fixed-point exact inversion for the
   Stable Diffusion 2.1 schedule (scaled-linear betas 0.00085 ... 0.012, 1000
   training steps, 50 DDIM steps 981, 961, ..., 1).

The bit accuracies and calibrated information values are those of Table 2
(results/phase4_analysis/information.csv and results/phase5_robustness/information.csv).
Only numpy and scipy are needed.
"""
import numpy as np
from scipy import integrate, optimize
from scipy.special import log_ndtr, ndtr

LN2 = np.log(2)


def gauss_information(s):
    """I(b; zhat) = 1 - E h2(Phi(k zhat)) with zhat ~ N(0, 1 + s^2), k = 1/(s sqrt(1 + s^2))."""
    k = 1 / (s * np.sqrt(1 + s * s))
    sd = np.sqrt(1 + s * s)

    def f(y):
        p = ndtr(k * y)
        h = -(p * log_ndtr(k * y) + (1 - p) * log_ndtr(-k * y)) / LN2
        return np.exp(-0.5 * (y / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) * h
    val, _ = integrate.quad(f, -12 * sd, 12 * sd, limit=400, epsabs=1e-12)
    return 1 - val


def linear_rate(a, s):
    """R(L) of Eq. (10) for the linear metric L(zhat) = a zhat under the Gaussian model."""
    k = 1 / (s * np.sqrt(1 + s * s))
    sd = np.sqrt(1 + s * s)

    def f(y):
        p = ndtr(k * y)
        c = (p * np.logaddexp(0, -a * y) + (1 - p) * np.logaddexp(0, a * y)) / LN2
        return np.exp(-0.5 * (y / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) * c
    val, _ = integrate.quad(f, -12 * sd, 12 * sd, limit=400, epsabs=1e-12)
    return 1 - val


def best_linear_rate(s):
    r = optimize.minimize_scalar(lambda a: -linear_rate(a, s), bounds=(0.01, 500), method="bounded",
                                 options={"xatol": 1e-6})
    return -r.fun


# channel, receiver (S standard, I improved), bit accuracy (%), calibrated information (Table 2)
TABLE2 = [("PNG", "S", 87.14, 0.5667), ("PNG", "I", 96.48, 0.8443),
          ("JPEG 90", "S", 83.25, 0.4473), ("JPEG 90", "I", 88.13, 0.5615),
          ("JPEG 70", "S", 78.12, 0.3164), ("JPEG 70", "I", 83.18, 0.4100),
          ("JPEG 50", "S", 74.79, 0.2458), ("JPEG 50", "I", 79.42, 0.3169),
          ("Resizing", "S", 81.69, 0.4128), ("Resizing", "I", 88.37, 0.5723),
          ("Noise", "S", 71.69, 0.1843), ("Noise", "I", 76.83, 0.2589),
          ("Blur", "S", 85.22, 0.5108), ("Blur", "I", 86.20, 0.5131),
          ("Median", "S", 83.08, 0.4482), ("Median", "I", 83.32, 0.4302)]

print("1. Gaussian reference model at the measured bit accuracy (Table 2)")
print("channel   Rx  sigma   Gauss.   calib/Gauss.  best linear/Gauss.")
for ch, rx, acc, cal in TABLE2:
    s = np.tan(np.pi * (1 - acc / 100))
    gi = gauss_information(s)
    print(f"{ch:9s} {rx}   {s:.4f}  {gi:.4f}  {100 * cal / gi:6.2f} %      {100 * best_linear_rate(s) / gi:.2f} %")

grid = np.linspace(0.10, 1.25, 47)
eff = np.array([best_linear_rate(s) / gauss_information(s) for s in grid])
print("\n2. Best linear metric over sigma = 0.10 ... 1.25 (47 points):")
print(f"   minimum share of I(b; zhat): {100 * eff.min():.2f} % (sigma = {grid[eff.argmin()]:.3f})")

betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
abar = np.cumprod(1 - betas)
cs = []
for t in range(981, 0, -20):
    a_t = abar[t]
    a_prev = abar[t - 20] if t >= 20 else abar[0]
    cs.append(np.sqrt(1 - a_t) - np.sqrt(a_t * (1 - a_prev) / a_prev))
cs = np.array(cs)
print("\n3. Exact inversion, x_t = Psi(x_t) = A x_t' + c_t eps(x_t):")
print(f"   c_t ranges from {cs.min():.4f} to {cs.max():.4f} over the 50 steps;")
print(f"   the iteration contracts if the guided noise predictor is less than {1 / cs.max():.1f}-Lipschitz.")
