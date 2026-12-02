# Overview of the Emulators <a name="overview"></a>

Emulators are Machine Learning models that map cosmological (and nuisance) parameters to cosmological data vectors, just like many numerical packages for corresponding observables. The advantage of emulators is the fast evaluation time. As cosmology moves into an era in which increasingly precise and high-resolution experiments require more and more computational resources, many traditional numerical packages become too slow in terms of evaluation time. Emulators are developed to overcome this issue and can widely replace many numerical packages in MCMCs.

In this repository, we provide emulators for various data vectors and in different architectures. The architectures include Residual Multi-Layer Perceptron, Transformer, Convolutional Neural Network, and Gaussian processing models.

## CMB Emulators <a name="CMB"></a>

Cosmic Microwave Background (CMB) emulators are trained to emulate `TT` (temperature auto spectrum), `TE` (temperature-polarization cross spectrum), and `EE` (polarization auto spectrum) power spectra output calculated by the `CAMB` Boltzmann code. 

We provide a few architecture options; for instance, the users can select `modeltype` to be either `TRF` (standing for Transformer) or `CNN` (standing for Convolutional Neural Network).  

Users then need to specify the corresponding emulator, which corresponds to a specific cosmological model, as well as a particular CAMB version and accuracy settings. This specification is done as follows.

**Step :one:**: Select the 'ordering' list, which needs to be the exact sequence of parameters input to the emulator.,

**Step :two:**: Select the emulator information files as shown below

    #Switch the prefix xy for (tt, te, ee)
    'xyfilename':   emulator model parameters and 
    'xyextraname': normalization factors, . 

**Step :three:**: Specify `ellmax`, which is the largest ell mode that the emulator is trained to evaluate.

**Step :four:**: If users want to sample the parameter `theta_*` (recommended) instead of `H_0`, specify the following parameters

     'thetaordering': # exact sequence of parameters input to the Gaussian Processing emulator.
     'GPfilename':    # Gaussian Processing for the mapping between theta_* and thetaordering params to H_0.
     'GPextraname':   # Gaussian Processing for the mapping between theta_* and thetaordering params to H_0.
     
## SN and BAO Emulators <a name="SNBAO"></a>

For Supernovae luminosity distances and BAO observable emulators, we adopt ResMLP for luminosity distance and Hubble parameter. On top of that, we have a Gaussian processing emulator for $r_{drag}$. The users again need to specify the emulator parameter, normalization factor file, and the corresponding PCA transformation matrix file directories. The specific redshift z grid file is also required. Furthermore, we have a parameter named 'offset' which refers to a possible artificial shift to the dataset for distance emulators, which is due to the fact that we need to lift all data points above 0 when there are negative distances for negative redshift during training (for the sake of better interpolation). Thus, we can take the logarithm of the distance to better emulate this function.

**Step :one:**: Select the 'ordering' list, which needs to be the exact sequence of parameters input to the emulator.,

**Step :two:**: Select the Hubbe Parameter emulator information files as shown below

    'filename':   emulator model parameters and 
    'extraname': normalization factors, . 

**Step :three:**: Specify `z` arrays for both H and distance, which are the redshift arrays on which the emulator will compute the data vector. Internally, we then save an interpolator to output values of H and distance at any redshift within the range.

**Step :four:**: Internally integrate to get the supernovae distance based on the output of Hubble emulator

**Step :five:**: Similarly specify the 'filename' and 'extraname' for the GP for $r_{drag}$ for BAO likelihoods.

## Matter power: Victoria Lloyd's hybrid emulator

The `emulmps` Cobaya theory block supports Victoria Lloyd's nonlinear
Mead2020 network. Select its files in the theory block's `extra_args`:

```yaml
nl_model_file: external_modules/data/emultrf/emulmps/w0wa_mead2020/emulator_mead2020.keras
nl_metadata_file: external_modules/data/emultrf/emulmps/w0wa_mead2020/metadata.joblib
param_order: [As_1e9, ns, H0, omegab, omegam, w, wa]
fixed_params: {mnu: 0.06}
```

Keep the linear model and metadata settings from the Cocoa example. These
nonlinear files are in the companion `emulators_data_lcdm` repository and
require Git LFS. The seven-input bundle has no baryonic-feedback temperature
or neutrino-mass input. Use fixed total neutrino mass 0.06 eV and plain
Mead2020 for the comparisons made here. The developer reports an amplitude
testing range of `1 <= As_1e9 <= 3.5`, plus padding; a wider project prior
is a deliberate test outside that reported range. The neutrino species
convention still needs confirmation against the training calculation.

The old model files remain available, but loading them with the new reader
does not guarantee identical predictions: the nonlinear analytic baseline
changed. Rerun the project's official hybrid-emulator tests before using
its outputs for inference. They compare the prediction difference directly
with the project's covariance and produce the Fisher-overlay accuracy plot.
Agreement near a fiducial point does not establish accuracy throughout a
prior. The derived `sigma8` now uses a radius of 8/h Mpc for the physical-Mpc
spectrum, correcting the earlier 8 Mpc radius without changing the spectra.

### Linear cold-matter power

To request `delta_nonu` (cold dark matter plus baryons), add these entries
inside `emulmps.extra_args`:

```yaml
cold_power: eisenstein_hu
cold_neutrino_species: 3
```

Choose the number of equal-mass neutrino species to match the physical
calculation. The current DES Cluster and DES 3PCF comparison benchmarks
use one massive species with total mass 0.06 eV, the fixed mass of the
seven-input bundle. This option supplies **linear** cold power for flat
LCDM and CPL with standard thermal neutrinos, N_eff=3.046 and T_CMB=2.7255 K.
The density auto-spectrum uses the pair `("delta_nonu", "delta_nonu")`.

The approximation is

$$P_{cb}(k,z) = P_{mm}(k,z)
  [T_{cb}^{\rm EH}(k,z)/T_{cb\nu}^{\rm EH}(k,z)]^2.$$

Both transfer functions use the same massive-neutrino cosmology. The common
master transfer function and common growth factor cancel, leaving the
relative growth terms of [Eisenstein and Hu's implementation](https://background.uchicago.edu/~whu/transfer/power.c)
and equations 12--14 of [their paper](https://arxiv.org/abs/astro-ph/9710252).
A massless transfer function in the numerator would target a different
physical spectrum. The finite-time fit also has a small residual from
unity at very small k; no extra normalization is imposed here.

For CPL, multiply the equality-normalized EH growth by
`sqrt(P_lin,CPL(k,z) / P_lin,LCDM(k,z))` at the same redshift and at Cocoa's
growth scale of 0.05 Mpc⁻¹. The matched LCDM spectrum keeps the other
cosmological parameters fixed. Both spectra use the selected linear
source, including the CAMB diagnostic route. At LCDM and at zero neutrino
mass the conversion needs no extra spectrum.

In the seven-cosmology spectrum pilot with one massive species at
0.06 eV, the isolated cold/total ratio residual reached 0.1182% over
z=0–4 and 0.4524% over z=0–50 for k=0.0001–10 Mpc⁻¹. These bounds
describe the pilot points. The comparison used CAMB total power to
isolate the field conversion. The linear NPCE loaded with the Mead2020
bundle gave $P_{\rm pred}/P_{\rm CAMB}=5.5553$ at z=0 and k=10 Mpc⁻¹
for As_1e9=2.1, ns=0.966, H0=61, Ωb=0.048, Ωm=0.22, w0=−1.7 and wa=1.28.
The bundle metadata gives marginal scaler limits. Joint training samples
were unavailable for that point.

In the DES Cluster ΛCDM 4x2pt+counts test at fixed mass, H0=69 and Omega_m of
0.30, 0.25 and 0.40, replacing cold power by total power gave direct-vector
covariance distances 3.17, 1.73 and 8.37. A constant `(1-f_nu)^-2` correction
gave 0.00770, 0.00418 and 0.0276. This scale-dependent ratio gave 0.0000216,
0.00000497 and 0.000156. The spectrum residual was below 0.034% over the
sampled k=0.0001--10 1/Mpc and z=0--2 grid. These tests isolate the field
conversion using CAMB total power; the neural-network error is additional.
They establish neither a whole-prior bound nor validity for varying mass.

The DES Cluster CPL 4×2pt+N follow-up replayed the largest discrepancy in
each E5 sample (zero-based broad row 40 and focused row 13). It kept the
CAMB background and total linear and nonlinear spectra, the nuisance
values, mask and covariance fixed. Only the cold input changed, to CAMB
linear total power times the deployed cold-to-total ratio. The resulting
direct-vector covariance distances were 0.002651 for the broad point and
0.00001298 for the focused point. The corresponding full emulator
distances were 90,310.44 and 122.72. Decomposing the full distance requires
the covariance cross term between the cold-only and remaining prediction
differences. This check covers the two selected CPL points.

The cold grid is stored in the current Cobaya state. Requesting it clears
older states; total and cold interpolation caches have distinct field keys.

### Cold velocity divergence

Redshift-space galaxy clustering depends on the peculiar velocity along the
line of sight. Request the linear pair `("theta_cb", "theta_cb")` from
`Pk_grid` or `Pk_interpolator` with the cold-power settings above. The
velocity divergence is normalized as $\theta_{cb}=-\nabla\cdot
\mathbf v_{cb}/(aH)$. In the subhorizon, pressureless growing-mode limit,
the continuity equation gives $P_{\theta\theta}=f^2 P_{cb}$ with
$f(k,z)=\tfrac12\,\partial\ln P_{cb}/\partial\ln a$. The provider
differentiates the emulated linear cold power in time at fixed physical
wavenumber. Both power fields have units of Mpc³ at k in Mpc⁻¹.

Request `sigma8_theta_cb_z` and `sigma8_cb_z` at the desired redshifts to
obtain the two root-mean-square fields in spheres of radius 8 Mpc/h.
Their ratio weights the scale-dependent velocity growth over the sphere.
The derivative can amplify small redshift-to-redshift power errors. The
two-cosmology test prints fractional differences from the independent
CAMB baryon and cold-dark-matter velocity combination used by DESI.

Run the tests from this repository with Cocoa active:

```bash
python -m pytest emulmps/tests/test_sigma8.py emulmps/tests/test_cold_power.py
```

# Credits <a name="appendix_proper_credits"></a>

<p align="center">
<img width="780" alt="students" src="https://github.com/user-attachments/assets/fbb00dc8-c196-43cc-9bb8-cea0bd929d5e">
</p>

This repo exists only because of the hard work of the Ph.D. students [Victoria Lloyd](https://vivianmiranda.academic.ws/people/3369-victoria-lloyd), [Evan Saraivanov](https://vivianmiranda.academic.ws/people/3365-evan-saraivanov), and [Yijie Zhu](https://vivianmiranda.academic.ws/people/3366-yijie-zhu), and was developed after the science of emulators was painstakingly tested in the following papers.

    @article{Zhu:2025jim,
        author = "Zhu, Yijie and Saraivanov, Evan and Kable, Joshua A. and Giannakopoulou, Artemis Sofia and Nijjar, Amritpal and Miranda, Vivian and Bonici, Marco and Eifler, Tim and Krause, Elisabeth",
        title = "{Attention-based Neural Network Emulators for Multi-Probe Data Vectors Part III: Modeling The Next Generation Surveys}",
        eprint = "2505.22574",
        archivePrefix = "arXiv",
        primaryClass = "astro-ph.CO",
        month = "5",
        year = "2025"
    }

    @article{Saraivanov:2024soy,
        author = "Saraivanov, Evan and Zhong, Kunhao and Miranda, Vivian and Boruah, Supranta S. and Eifler, Tim and Krause, Elisabeth",
        title = "{Attention-based neural network emulators for multiprobe data vectors. II. Assessing tension metrics}",
        eprint = "2403.12337",
        archivePrefix = "arXiv",
        primaryClass = "astro-ph.CO",
        doi = "10.1103/PhysRevD.111.123520",
        journal = "Phys. Rev. D",
        volume = "111",
        number = "12",
        pages = "123520",
        year = "2025"
    }

    @article{Zhong:2024xuk,
        author = "Zhong, Kunhao and Saraivanov, Evan and Caputi, James and Miranda, Vivian and Boruah, Supranta S. and Eifler, Tim and Krause, Elisabeth",
        title = "{Attention-based neural network emulators for multiprobe data vectors. I. Forecasting the growth-geometry split}",
        eprint = "2402.17716",
        archivePrefix = "arXiv",
        primaryClass = "astro-ph.CO",
        doi = "10.1103/PhysRevD.111.123519",
        journal = "Phys. Rev. D",
        volume = "111",
        number = "12",
        pages = "123519",
        year = "2025"
    }

The original code we used in these three papers has only partial integration to Cocoa and was based on an underlying infrastructure developed by Supranta S. Boruah for the paper (please cite it as well)

    @article{Boruah:2022uac,
        author = "Boruah, Supranta S. and Eifler, Tim and Miranda, Vivian and M, Sai Krishanth P.",
        title = "{Accelerating cosmological inference with Gaussian processes and neural networks {\textendash} an application to LSST Y1 weak lensing and galaxy clustering}",
        eprint = "2203.06124",
        archivePrefix = "arXiv",
        primaryClass = "astro-ph.CO",
        doi = "10.1093/mnras/stac3417",
        journal = "Mon. Not. Roy. Astron. Soc.",
        volume = "518",
        number = "4",
        pages = "4818--4831",
        year = "2022"
    }

Our Matter Power Spectrum emulator also depends on a modified version of `symbolic_pk`. We basically use the EH code with modifications we are implementing to make it faster. So please also cite

    @article{Bartlett:2023cyr,
        author = "Bartlett, Deaglan J. and Kammerer, Lukas and Kronberger, Gabriel and Desmond, Harry and Ferreira, Pedro G. and Wandelt, Benjamin D. and Burlacu, Bogdan and Alonso, David and Zennaro, Matteo",
        title = "{A precise symbolic emulator of the linear matter power spectrum}",
        eprint = "2311.15865",
        archivePrefix = "arXiv",
        primaryClass = "astro-ph.CO",
        doi = "10.1051/0004-6361/202348811",
        journal = "Astron. Astrophys.",
        volume = "686",
        pages = "A209",
        year = "2024"
    }
