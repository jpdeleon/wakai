import numpy as np
import pytest

from gui.backend._density import log_age_density_to_myr_density


def test_converted_density_integrates_to_one_over_linear_age():
    # A flat density per unit log10(age/yr) over 1-13000 Myr (log 6 to 10.1)
    # -- same range/shape convention as EAGLES's own lAges grid.
    log_age_yr = np.linspace(6.0, 10.1, 821)
    flat_log_density = np.ones_like(log_age_yr) / (log_age_yr[-1] - log_age_yr[0])

    age_myr, density_myr = log_age_density_to_myr_density(log_age_yr, flat_log_density)

    assert age_myr[0] == pytest.approx(10.0 ** (log_age_yr[0] - 6.0))
    assert np.trapezoid(density_myr, age_myr) == pytest.approx(1.0)


def test_flat_log_age_density_becomes_a_falling_myr_density():
    # A density that is flat in log(age) is *not* flat in linear age -- it
    # must fall off as 1/age (the Jacobian) once converted, i.e. old ages
    # get much less weight per unit Myr than young ages do.
    log_age_yr = np.linspace(6.0, 10.1, 821)
    flat_log_density = np.ones_like(log_age_yr) / (log_age_yr[-1] - log_age_yr[0])

    age_myr, density_myr = log_age_density_to_myr_density(log_age_yr, flat_log_density)

    assert density_myr[0] > density_myr[-1]
    # Analytically density_myr(a) ~ 1/a, so the first/last ratio should
    # track the inverse ratio of their ages.
    ratio_density = density_myr[0] / density_myr[-1]
    ratio_age = age_myr[-1] / age_myr[0]
    assert ratio_density == pytest.approx(ratio_age, rel=0.02)


def test_peaked_log_age_density_preserves_peak_location():
    # A narrow log-age posterior peaked at 100 Myr should still peak at
    # (approximately) 100 Myr after conversion -- the Jacobian varies too
    # slowly across a narrow peak to shift it noticeably.
    log_age_yr = np.linspace(6.0, 10.1, 4001)
    peak_log_age = np.log10(100e6)
    log_density = np.exp(-0.5 * ((log_age_yr - peak_log_age) / 0.05) ** 2)

    age_myr, density_myr = log_age_density_to_myr_density(log_age_yr, log_density)

    peak_age_myr = age_myr[np.argmax(density_myr)]
    assert peak_age_myr == pytest.approx(100.0, rel=0.05)
