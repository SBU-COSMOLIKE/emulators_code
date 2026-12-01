"""Check the FFTLog sigma8(z) of emulmps against exact results and CAMB.

sigma8(z) is the root-mean-square linear density contrast in a uniform
sphere of radius 8 Mpc/h. emulmps computes it from its own linear P(k, z)
with an FFTLog transform (see the comment block above _fftlog_tophat_plan in
emulmps.py), for total matter (product sigma8_z) and for cold dark matter +
baryons (product sigma8_cb_z, from the Eisenstein-Hu cold power).

The checks, from the integral alone to the emulator:

1. Pure power laws, where the variance is known in closed form.
2. The same CAMB linear spectrum fed to the FFTLog, to a direct quadrature
   written only for this test, and compared with CAMB's own sigma8 and
   sigma8_cb. Same input, so any difference measures the integral.
3. The Cobaya block at the fiducial and 20 points inside the training box
   of the linear emulator, against CAMB at the same points. This measures
   the emulator, not the integral.

Run with Cocoa's Python and ROOTDIR set, from this repository:
python -m pytest emulmps/tests/test_sigma8_z.py. CAMB runs 22 times (about
half a minute); the networks are the installed npce linear model.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

from emulmps.emulmps import (
    _fftlog_tophat_plan,
    _fftlog_tophat_sigma,
    _fftlog_tophat_sigma2,
    _ln_tophat_mellin,
    emulmps,
)

camb = pytest.importorskip("camb")

# The emulator k grid (1/Mpc): 500 nodes uniform in ln k on [10^-5.1, 100],
# cut at the block's default kmax_cut = 50 1/Mpc.
EMULATOR_K = np.logspace(-5.1, 2.0, 500)
EMULATOR_K = EMULATOR_K[EMULATOR_K <= 50.0]

# Redshifts of the CAMB comparisons (CAMB solves for each one).
REDSHIFTS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]

# Fiducial cosmology; mnu = 0.06 eV in one massive species, as the
# emulator's fixed_params and cold_neutrino_species below.
FIDUCIAL = {
    "As_1e9": 2.1,
    "ns": 0.966,
    "H0": 67.0,
    "omegab": 0.049,
    "omegam": 0.315,
    "w": -1.0,
    "wa": 0.0,
}

# Central part of the npce training box (As_1e9 0.88-3.62, ns 0.79-1.06,
# H0 53-90, omegab 0.028-0.072, omegam 0.185-0.515, w0 + wa up to -0.40),
# where the emulator is meant to be used.
TEST_BOX = {
    "As_1e9": (1.7, 2.5),
    "ns": (0.92, 1.0),
    "H0": (60.0, 78.0),
    "omegab": (0.04, 0.058),
    "omegam": (0.25, 0.40),
    "w": (-1.2, -0.8),
    "wa": (-0.5, 0.3),
}

# Largest |relative error| allowed in test_emulator_against_camb: about
# twice the maxima measured on 2026-12-01 (see the printed values).
# Measured: sigma8_z 1.18e-3, sigma8_cb_z 1.31e-3, derived sigma8 1.0e-7.
TOTAL_BOUND = 2.5e-3
COLD_BOUND = 2.5e-3
DERIVED_BOUND = 1.0e-6


def camb_results(point, kmax, accurate=False):
    """Run CAMB at one point with the parameter map of the Cocoa yamls.

    omegach2 = (omegam - omegab) h^2 - omeganuh2, with the massive-neutrino
    density of 0.06 eV in one species (CAMB's own conversion).

    Arguments:
      point = dict with the FIDUCIAL keys
      kmax     = largest k of the transfer functions, in 1/Mpc
      accurate = True raises CAMB's accuracy for its own sigma8: at the
                 default settings CAMB's sigma8 moves by 1e-4 with
                 k_per_logint; AccuracyBoost 2 and k_per_logint 30 settle it

    Returns:
      camb.CAMBdata with the linear spectra at REDSHIFTS
    """
    h = point["H0"] / 100.0
    omeganuh2 = 0.06 * (3.046 / 3.0)**0.75 / 94.0708
    params = camb.set_params(
        H0=point["H0"],
        ombh2=point["omegab"] * h**2,
        omch2=(point["omegam"] - point["omegab"]) * h**2 - omeganuh2,
        mnu=0.06,
        num_massive_neutrinos=1,
        As=1e-9 * point["As_1e9"],
        ns=point["ns"],
        w=point["w"],
        wa=point["wa"],
        dark_energy_model="ppf",
        WantTransfer=True,
        kmax=kmax,
        redshifts=REDSHIFTS,
    )
    if accurate:
        params.Accuracy.AccuracyBoost = 2.0
        params.set_matter_power(redshifts=REDSHIFTS, kmax=kmax, k_per_logint=30)
    return camb.get_results(params)


def quadrature_sigma8(log_power, k, radius):
    """Return sigma(radius) by direct quadrature, for this test only.

    Same input as the FFTLog: ln P splined in ln k inside the grid and
    continued as the end power laws outside, then Simpson's rule in ln k on
    [1e-7, 1e4] 1/Mpc with 8000 intervals (2000 already agree to 1e-7).
    """
    lnk_grid = np.log(k)
    u = np.linspace(np.log(1e-7), np.log(1e4), 8001)
    x = np.exp(u) * radius
    # W(x) loses all digits for small x; use its series 1 - x^2/10 there
    window = np.empty_like(x)
    small = x < 1e-3
    window[small] = 1.0 - x[small]**2 / 10.0
    large = ~small
    window[large] = 3.0 * (np.sin(x[large]) - x[large] * np.cos(x[large])) / x[large]**3
    result = []
    for row in log_power:
        spline = CubicSpline(lnk_grid, row)
        log_p = spline(u)
        low = u < lnk_grid[0]
        high = u > lnk_grid[-1]
        slope_low = (row[1] - row[0]) / (lnk_grid[1] - lnk_grid[0])
        slope_high = (row[-1] - row[-2]) / (lnk_grid[-1] - lnk_grid[-2])
        log_p[low] = row[0] + slope_low * (u[low] - lnk_grid[0])
        log_p[high] = row[-1] + slope_high * (u[high] - lnk_grid[-1])
        integrand = np.exp(3.0 * u + log_p) / (2.0 * np.pi**2) * window**2
        result.append(np.sqrt(simpson(integrand, x=u)))
    return np.array(result)


@pytest.mark.parametrize("slope", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("h", [0.55, 0.85])
def test_power_laws_match_closed_form(slope, h):
    """Delta^2 = A k^s integrates to A R^-s Mellin(s) at every radius.

    s = 0.5 grows towards low k after the k^-0.8 weight and s = 1, 2 towards
    high k, so all branches of the analytic tail subtraction run.
    """
    amplitude = 3.0
    plan = _fftlog_tophat_plan(EMULATOR_K)
    log_power = np.log(2.0 * np.pi**2 * amplitude * EMULATOR_K**(slope - 3.0))
    radius = 8.0 / h
    actual = _fftlog_tophat_sigma(log_power[None, :], plan, radius=radius)[0]
    expected = np.sqrt(
        amplitude * radius**-slope * np.exp(_ln_tophat_mellin(slope).real))
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.fixture(scope="module")
def fiducial_camb():
    """CAMB at the fiducial: (h, ln P_tot, ln P_cb, sigma8, sigma8_cb), z rows."""
    results = camb_results(FIDUCIAL, kmax=60.0, accurate=True)
    log_power = {}
    for field in ("delta_tot", "delta_nonu"):
        interpolator = results.get_matter_power_interpolator(
            nonlinear=False, hubble_units=False, k_hunit=False,
            var1=field, var2=field)
        log_power[field] = np.log(interpolator.P(REDSHIFTS, EMULATOR_K, grid=True))
    # CAMB lists its own results from high to low z; reverse to REDSHIFTS order
    sigma8 = results.get_sigma8()[::-1]
    sigma8_cb = results.get_sigmaR(
        R=8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=True)[::-1]
    return FIDUCIAL["H0"] / 100.0, log_power, sigma8, sigma8_cb


def test_fftlog_matches_camb_and_quadrature(fiducial_camb):
    """The FFTLog integral of CAMB's spectrum reproduces CAMB's sigma8."""
    h, log_power, sigma8_camb, sigma8_cb_camb = fiducial_camb
    plan = _fftlog_tophat_plan(EMULATOR_K)
    for field, reference in (("delta_tot", sigma8_camb),
                             ("delta_nonu", sigma8_cb_camb)):
        fftlog = _fftlog_tophat_sigma(log_power[field], plan, radius=8.0 / h)
        quadrature = quadrature_sigma8(log_power[field], EMULATOR_K, 8.0 / h)
        # measured 3e-8 (FFTLog vs quadrature) and 2.4e-5 (vs CAMB's own
        # integration on its transfer k grid) at the fiducial
        np.testing.assert_allclose(fftlog, quadrature, rtol=1e-6)
        np.testing.assert_allclose(fftlog, reference, rtol=5e-5)


def test_threads_give_identical_results(fiducial_camb):
    """Each row is transformed on its own: any thread count, same bits."""
    h, log_power, _, _ = fiducial_camb
    plan = _fftlog_tophat_plan(EMULATOR_K)
    # 125 rows, the bihalofit background grid size, to give threads work
    rows = np.repeat(log_power["delta_tot"], 14, axis=0)[:125]
    one = _fftlog_tophat_sigma2(rows, plan, workers=1)
    for workers in (4, 8):
        other = _fftlog_tophat_sigma2(rows, plan, workers=workers)
        np.testing.assert_array_equal(one, other)


def test_emulator_against_camb():
    """emulmps sigma8_z and sigma8_cb_z against CAMB inside the training box."""
    from cobaya.model import get_model

    root = Path(os.environ["ROOTDIR"])
    data = root / "external_modules/data/emultrf/emulmps"
    params = {
        "As_1e9": {"prior": {"min": 0.9, "max": 3.6}},
        "ns": {"prior": {"min": 0.8, "max": 1.06}},
        "H0": {"prior": {"min": 54.0, "max": 89.0}},
        "omegab": {"prior": {"min": 0.03, "max": 0.07}},
        "omegam": {"prior": {"min": 0.19, "max": 0.51}},
        "w": {"prior": {"min": -2.0, "max": 0.1}},
        "wa": {"prior": {"min": -2.0, "max": 1.0}},
        "sigma8": {"derived": True},
    }
    info = {
        "params": params,
        "likelihood": {"one": None},
        "theory": {"emulmps": {
            "external": emulmps,
            "stop_at_error": True,
            "provides": ["sigma8"],
            "extra_args": {
                "model_file": str(data / "npce_emul/emulator_npce.keras"),
                "metadata_file": str(data / "npce_emul/metadata.joblib"),
                "param_order": ["As_1e9", "ns", "H0", "omegab", "omegam", "w", "wa"],
                "fixed_params": {"mnu": 0.06},
                "cold_power": "eisenstein_hu",
                "cold_neutrino_species": 1,
            },
        }},
    }
    model = get_model(info)
    try:
        model.add_requirements({
            "sigma8_z": {"z": REDSHIFTS},
            "sigma8_cb_z": {"z": REDSHIFTS},
        })
        theory = model.theory["emulmps"]

        # the fiducial, then 20 points drawn uniformly in TEST_BOX
        generator = np.random.default_rng(seed=20261201)
        points = [FIDUCIAL]
        for _ in range(20):
            point = {}
            for name, (low, high) in TEST_BOX.items():
                point[name] = float(generator.uniform(low, high))
            points.append(point)

        error_total = []
        error_cold = []
        error_derived = []
        for point in points:
            assert np.isfinite(model.logposterior(point, cached=False).loglike)
            sigma8_z = theory.get_sigma8_z(REDSHIFTS)
            sigma8_cb_z = theory.get_sigma8_cb_z(REDSHIFTS)
            results = camb_results(point, kmax=10.0)
            reference = results.get_sigma8()[::-1]
            reference_cb = results.get_sigmaR(
                R=8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=True)[::-1]
            error_total.append(sigma8_z / reference - 1.0)
            error_cold.append(sigma8_cb_z / reference_cb - 1.0)
            # (c) the existing derived sigma8 (trapezoid on the same grid)
            error_derived.append(theory.get_sigma8() / sigma8_z[0] - 1.0)

        error_total = np.abs(np.array(error_total))
        error_cold = np.abs(np.array(error_cold))
        error_derived = np.abs(np.array(error_derived))
        print(f"\nsigma8_z    max |rel err| vs CAMB: {error_total.max():.3e}"
              f" (fiducial {error_total[0].max():.3e})")
        print(f"sigma8_cb_z max |rel err| vs CAMB: {error_cold.max():.3e}"
              f" (fiducial {error_cold[0].max():.3e})")
        print(f"derived sigma8 vs sigma8_z(0)   : {error_derived.max():.3e}")
        # bounds: about twice the maxima measured on 2026-12-01
        assert error_total.max() < TOTAL_BOUND
        assert error_cold.max() < COLD_BOUND
        assert error_derived.max() < DERIVED_BOUND
    finally:
        model.close()


class PowerLawSpectrum:
    """Stand-in for the networks: P = 2 pi^2 3 k^-2 at four redshifts."""

    Z_MODES = np.array([0.0, 1.0, 2.0, 3.0])

    def get_pks(self, parameters, use_syren=False):
        power = 2.0 * np.pi**2 * 3.0 * EMULATOR_K**-2.0
        return EMULATOR_K, self.Z_MODES, np.tile(power, (4, 1))

    def has_nl_model(self):
        return False


class FixedPointBlock(emulmps):
    """emulmps without networks or yaml: fixed inputs, no k cut."""

    def _emul_param_vector(self, params):
        return [2.1, 0.96, 67.0, 0.049, 0.315, -1.0, 0.0, 7.8, 0.06]

    def _k_keep(self, k_mpc):
        return None


def test_nothing_computed_unless_requested():
    """The switch: sigma8 products exist only after must_provide asks."""
    import logging
    from cobaya.log import LoggedError

    # __new__ makes the object without Cobaya's initialization; the
    # attributes calculate and must_provide read are set by hand below
    theory = FixedPointBlock.__new__(FixedPointBlock)
    theory._emulator = PowerLawSpectrum()
    theory.log = logging.getLogger("sigma8_z_test")
    theory._states = []
    theory.use_syren = False
    theory._use_camb = False
    theory._need_cold_power = False
    theory._sigma8_pools = {}
    theory._fftlog_plan = None
    theory._fft_workers = 1
    theory.output_params = []
    theory.stop_at_error = True
    theory.cold_power = None

    state = {}
    assert theory.calculate(state)
    assert "sigma8_z" not in state
    assert theory._fftlog_plan is None

    with pytest.raises(LoggedError, match="cold_power: eisenstein_hu"):
        theory.must_provide(sigma8_cb_z={"z": [0.0]})
    with pytest.raises(LoggedError, match="emulator grid covers"):
        theory.must_provide(sigma8_z={"z": [0.0, 60.0]})

    # once requested, sigma8_z is computed and read back at a subset of z;
    # P = 2 pi^2 A k^-2 has sigma^2 = A R^-1 Mellin(1) exactly
    theory.must_provide(sigma8_z={"z": [0.0, 2.0]})
    state = {}
    assert theory.calculate(state)
    # Cobaya keeps the last state in _current_state (read by current_state)
    theory._current_state = state
    expected = np.sqrt(3.0 * 67.0 / 800.0 * np.exp(_ln_tophat_mellin(1.0).real))
    np.testing.assert_allclose(theory.get_sigma8_z([2.0]), [expected], rtol=1e-10)
    with pytest.raises(LoggedError, match="not computed for all z"):
        theory.get_sigma8_z([1.0])
