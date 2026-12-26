"""Change-of-variables helper for age PDFs expressed per unit log10(age/yr).

Needs only numpy, unlike the run_*.py wrapper scripts themselves (each of
which imports a heavy external package available only in its own conda
env/venv), so this is importable directly for unit testing.
"""
import numpy as np


def log_age_density_to_myr_density(log_age_yr, density_per_dex):
    """Convert a PDF normalized per unit log10(age/yr) -- `density_per_dex`,
    evaluated at `log_age_yr` -- into a PDF normalized per unit linear age
    in Myr.

    The two are related by the change-of-variables Jacobian
        p_age(a) = p_logage(u) / (a * ln(10)),   u = log10(a/yr)
    (a in Myr, so a = 10**(log_age_yr - 6)). Skipping this and treating a
    log-age density as if it were already a Myr density -- which is what
    EAGLES's own plotting code does when it labels the y-axis "P(log Age)"
    but callers then plot against a linear/Myr x-axis -- systematically
    over-weights old ages relative to young ones, by a factor (a * ln 10)
    that grows across the whole age range.

    Returns (age_myr, density_per_myr); the latter is renormalized
    (trapezoidal integral over age_myr) to guard against the residual
    discretization error from evaluating the Jacobian at bin centers rather
    than analytically integrating it across each bin.
    """
    log_age_yr = np.asarray(log_age_yr, dtype=float)
    density_per_dex = np.asarray(density_per_dex, dtype=float)
    age_myr = 10.0 ** (log_age_yr - 6.0)
    density_per_myr = density_per_dex / (age_myr * np.log(10.0))
    area = np.trapezoid(density_per_myr, age_myr)
    if area > 0:
        density_per_myr = density_per_myr / area
    return age_myr, density_per_myr
