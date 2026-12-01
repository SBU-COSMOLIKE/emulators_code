"""Check the Eisenstein-Hu cold-field approximation and Cobaya state changes.

Run with Cocoa's Python and ROOTDIR set. The network test uses the ordinary
installed linear and Mead2020 files; it does not run CAMB or a survey.
"""

import logging
import os
from pathlib import Path

import numpy as np
import pytest

from cobaya.log import LoggedError
from emulmps.emulmps import PowerSpectrumInterpolator, emulmps


def test_ratio_limits_and_species():
    theory = emulmps.__new__(emulmps)
    theory.log = logging.getLogger("cold_power_test")
    theory.cold_neutrino_species = 1
    parameters = [2.1, 0.96, 69.0, 0.048, 0.3, -1.0, 0.0, 7.8, 0.06]
    k = np.array([1e-10, 0.01, 1e5])
    z = np.array([0.0, 1.0, 2.0])
    fraction = 0.06 * (3.046 / 3)**0.75 / 94.0708 / (0.3 * 0.69**2)
    first = theory._cold_power_ratio(k, z, parameters)
    # The finite-time growth fit has a small residual at k=0 (3.9e-5
    # here); it does not impose the exact infinite-growth limit.
    np.testing.assert_allclose(first[:, 0], 1.0, atol=5e-5, rtol=0)
    np.testing.assert_allclose(first[:, -1], (1 - fraction)**-2, rtol=1e-10)
    assert np.all((first >= 1.0) & (first <= (1 - fraction)**-2 * (1 + 1e-12)))
    theory.cold_neutrino_species = 3
    third = theory._cold_power_ratio(k, z, parameters)
    assert np.all(third[:, 1] > first[:, 1])
    parameters[5] = -0.9
    with pytest.raises(LoggedError, match="matched LCDM growth"):
        theory._cold_power_ratio(k, z, parameters)
    parameters[-1] = 0.0
    np.testing.assert_array_equal(theory._cold_power_ratio(k, z, parameters), 1.0)


def test_cobaya_cold_grid_and_revisited_cosmology():
    """Requests, interpolation and A-to-B-to-A must preserve field identity."""
    from cobaya.model import get_model

    root = Path(os.environ["ROOTDIR"])
    data = root / "external_modules/data/emultrf/emulmps"
    info = {
        "params": {
            "As_1e9": 2.1, "ns": 0.96, "H0": 69.0, "omegab": 0.048,
            "omegam": {"prior": {"min": 0.2, "max": 0.5}},
            "w": {"prior": {"min": -1.3, "max": -0.7}},
            "wa": {"prior": {"min": -0.5, "max": 0.5}},
            "sigma8": {"derived": True},
        },
        "likelihood": {"one": None},
        "theory": {"emulmps": {
            "external": emulmps,
            "stop_at_error": True,
            "provides": ["sigma8"],
            "extra_args": {
                "model_file": str(data / "npce_emul/emulator_npce.keras"),
                "metadata_file": str(data / "npce_emul/metadata.joblib"),
                "nl_model_file": str(data / "w0wa_mead2020/emulator_mead2020.keras"),
                "nl_metadata_file": str(data / "w0wa_mead2020/metadata.joblib"),
                "param_order": ["As_1e9", "ns", "H0", "omegab", "omegam", "w", "wa"],
                "fixed_params": {"mnu": 0.06},
                "cold_power": "eisenstein_hu",
                "cold_neutrino_species": 1,
            },
        }},
    }
    model = get_model(info)
    try:
        lcdm = {"omegam": 0.3, "w": -1.0, "wa": 0.0}
        cpl = dict(lcdm, w=-1.15, wa=0.4)
        theory = model.theory["emulmps"]
        model.add_requirements({"Pk_interpolator": {
            "z": [0.0, 1.0], "k_max": 5.0, "nonlinear": (False, True),
            "vars_pairs": [["delta_tot", "delta_tot"]],
        }})
        total_only = {}
        for point in (lcdm, cpl):
            assert np.isfinite(model.logposterior(point, cached=False).loglike)
            total_only[point["w"], point["wa"]] = (
                theory.get_Pk_grid()[2].copy(),
                theory.get_Pk_grid(nonlinear=True)[2].copy(),
                theory.get_sigma8(),
            )
        with pytest.raises(LoggedError, match="not computed"):
            theory.get_Pk_grid(var_pair=("delta_nonu", "delta_nonu"))

        # Adding a field invalidates the earlier total-only cached state.
        model.add_requirements({"Pk_interpolator": {
            "z": [0.0, 1.0], "k_max": 5.0, "nonlinear": False,
            "vars_pairs": [["delta_nonu", "delta_nonu"]],
        }})
        predictions = []
        for step, point in enumerate((lcdm, cpl, lcdm)):
            assert np.isfinite(model.logposterior(point, cached=(step == 2)).loglike)
            if step == 0:
                lcdm_state = theory.current_state
            if step == 2:
                assert theory.current_state is lcdm_state
            k, z, cold = theory.get_Pk_grid(var_pair=("delta_nonu", "delta_nonu"))
            total = theory.get_Pk_grid()[2]
            before_linear, before_nonlinear, before_sigma8 = total_only[point["w"], point["wa"]]
            np.testing.assert_array_equal(total, before_linear)
            np.testing.assert_array_equal(theory.get_Pk_grid(nonlinear=True)[2], before_nonlinear)
            assert np.isfinite(before_sigma8)
            assert theory.get_sigma8() == before_sigma8
            assert np.all(np.isfinite(cold) & (cold > 0))
            parameters = [2.1, 0.96, 69.0, 0.048, point["omegam"],
                          point["w"], point["wa"], 7.8, 0.06]
            rescaling = None
            if point is cpl:
                at_growth_k = [
                    PowerSpectrumInterpolator(z, k, np.log(power.astype(float)), logP=True)
                    .P(z, 0.05) for power in (total, total_only[-1.0, 0.0][0])
                ]
                rescaling = np.sqrt(at_growth_k[0] / at_growth_k[1])
            ratio = theory._cold_power_ratio(k, z, parameters, rescaling)
            if point is lcdm:
                np.testing.assert_array_equal(cold, total * ratio)
            else:
                np.testing.assert_allclose(cold, total * ratio, rtol=1e-14, atol=0)
            interp = theory.get_Pk_interpolator(var_pair=("delta_nonu", "delta_nonu"), extrap_kmax=250.0)
            predictions.append(interp.P([0.0, 1.0], [0.01, 0.1, 5.0, 250.0]).copy())
        np.testing.assert_array_equal(predictions[0], predictions[2])
        assert not np.array_equal(predictions[0], predictions[1])
        with pytest.raises(LoggedError, match="linear cold power only"):
            theory.get_Pk_interpolator(var_pair=("delta_nonu", "delta_nonu"), nonlinear=True)
        with pytest.raises(LoggedError, match="Unsupported matter fields"):
            theory.get_Pk_grid(var_pair=("delta_tot", "delta_nonu"))
    finally:
        model.close()


def test_ratio_against_saved_camb_fields():
    """Compare to independent CAMB cb and total fields, not our own fit."""
    rows = np.loadtxt(Path(__file__).with_name("camb_cold_total_mnu006.txt"))
    theory = emulmps.__new__(emulmps)
    theory.log = logging.getLogger("cold_power_test")
    for omega, h, species, k, z, total_over_cold in rows:
        theory.cold_neutrino_species = int(species)
        parameters = [2.19, 0.96859, 100*h, 0.048, omega, -1.0, 0.0, 7.8, 0.06]
        ratio = theory._cold_power_ratio(np.array([k]), np.array([z]), parameters)[0, 0]
        assert abs(total_over_cold * ratio - 1) < 5e-4


def test_cpl_ratio_against_saved_camb_fields():
    """Isolate the field conversion at the spectrum pilot's saved points."""
    rows = np.loadtxt(Path(__file__).with_name("camb_cpl_cold_total_mnu006.txt"))
    theory = emulmps.__new__(emulmps)
    theory.log = logging.getLogger("cold_power_test")
    theory.cold_neutrino_species = 1
    for omega, h, w, wa, k, z, total_over_cold, growth_rescaling in rows:
        parameters = [2.1, 0.966, 100*h, 0.048, omega, w, wa, 7.8, 0.06]
        ratio = theory._cold_power_ratio(
            np.array([k]), np.array([z]), parameters, np.array([growth_rescaling]),
        )[0, 0]
        # Pilot maxima 0.1182% at z<=4 and 0.4524% through z=50.
        tolerance = 1.3e-3 if z <= 4 else 4.7e-3
        assert abs(total_over_cold * ratio - 1) < tolerance


def test_cpl_camb_linear_source_uses_camb_anchor():
    """A CAMB diagnostic run must use both spectra from CAMB."""
    k = np.array([0.01, 0.05, 0.10, 0.20])
    z = np.array([0.0, 0.5, 1.0, 2.0])
    ones = np.ones((z.size, k.size))

    class TestLinearGrid:
        def get_pks(self, params, use_syren):
            return k, z, ones

        def has_nl_model(self):
            return False

    class TestCambGrowth(emulmps):
        def _camb_lin_and_boost(self, params, k_mpc, z_array):
            self.camb_calls.append(params.copy())
            return (ones if params["w0"] == -1.0 else 4 * ones), ones

        def _compare_with_camb(self, *args):
            pass

    theory = TestCambGrowth.__new__(TestCambGrowth)
    theory.log = logging.getLogger("cold_power_test")
    theory.param_order = ["As_1e9", "ns", "H0", "omegab", "omegam", "w0", "wa"]
    theory.fixed_params = {"HMCode_logT_AGN": 7.8, "mnu": 0.06}
    theory.lin_source = "camb"
    theory.boost_source = "camb"
    theory._use_camb = True
    theory.cold_neutrino_species = 1
    theory.kmax_cut = None
    theory.use_syren = False
    theory.stop_at_error = True
    theory._emulator = TestLinearGrid()
    theory._sigma8_pools = {}
    theory.camb_calls = []
    point = dict(As_1e9=2.1, ns=0.966, H0=69.0, omegab=0.048, omegam=0.3,
                 w0=-0.9, wa=0.2, omegabh2=0.0228, omegach2=0.1194)
    theory._need_cold_power = False
    assert theory.calculate({}, want_derived=False, **point)
    assert theory.camb_calls == [point]

    theory.camb_calls.clear()
    theory._need_cold_power = True
    state = {}
    assert theory.calculate(state, want_derived=False, **point)
    assert theory.camb_calls == [point, dict(point, w0=-1.0, wa=0.0)]
    expected = theory._cold_power_ratio(
        k, z, theory._emul_param_vector(point), np.full(z.size, 2.0),
    )
    cold = state[("Pk_grid", False, "delta_nonu", "delta_nonu")][2]
    np.testing.assert_allclose(cold, 4 * expected, rtol=1e-14, atol=0)
