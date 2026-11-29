"""
gsmq: Generalized Standard Material forward solver for seismic attenuation.

A verified implementation of the two-potential GSM framework: a material is specified by a
convex free energy Psi and a convex dissipation potential Phi (matrices K, H, B, C_u); the
generalized eigenproblem K v = lambda H v gives a Prony relaxation spectrum, and the attenuation
is the frame-independent loss tangent Q^-1 = M''/M' = J''/J'. The equations are those of
Paper I (framework and shear deformation) and Paper II (bulk attenuation in fluid- and melt-bearing rock) and
their Supporting Information; docs/priors.md lists the checks.

New to the package? Work through tutorials/ (six executed notebooks), then docs/index.md
(theory, model catalogue, API) and demos/README.md.

Public API (single import ``import gsmq``):
    GSMModel, is_spd, Q_spectrum                        (core + helper)
    MaxwellModel, StandardLinearSolid, BurgersModel,
    AndradeModel, ExtendedBurgersModel, SquirtFlowModel (standard models)
    OlivineJF10, MushJF10, BackstressModel              (calibrated materials)
    OlivineModel, MushModel, OLIVINE_DEFAULTS           (v1, reference only)
    DislocationCreep, DISLOCATION_OLIVINE               (nonlinear dislocation creep/anelasticity)
    SCAMModel, SCAM_WESTERLY, SCAM_DARLEY_DALE          (sub-critical brittle damage)
    NonAssociativeGSM, ArmstrongFrederick,
    run_scam_bipotential, run_dislocation_bipotential   (non-associative bipotential track, dissipation rate D>=0)
    DruckerPrager                                       (non-associated Drucker-Prager integrator, bipotential form,
                                                         closed-form step + consistent tangent)
    bipotential_solver                                  (submodule: general frozen-force solver for one step of
                                                         any bipotential law; laws, StepResult, solve_step)
    arrhenius_shift, grainsize_shift, water_shift       (relaxation-time scaling laws)
    parallel_mechanisms, loss_decomposition,
    voigt, reuss, hashin_shtrikman, Qinv_of,
    melt_contiguity, melt_skeleton_factor,
    crack_density_modulus                               (linear homogenization: co-active
                                                         mechanisms + multiphase/melt/crack mixing)
    vbr_bridge, vbr_reference                           (submodules: VBR-calculator comparison)
    KelvinVoigtModel, AndradeCreepModel, SundbergCooperModel,
    ColeModel, IsotropicGSM, bulk_maxwell, bulk_sls,
    pseudo_andrade_maxwell, powerlaw_tangent_maxwell,
    composite_tangent_maxwell, creep_function,
    relaxation_function, kk_storage_from_loss           (rheology_library: published models as GSMs;
                                                         catalogue in docs/models/index.md)
Submodules (``gsmq.<name>``): thermometry, inversion (Paper-1 spectrum and (T, d) grid inversion),
    readouts (every response function of one GSM), linearise (exact tangents of nonlinear potentials),
    composite (composite olivine creep with grain-size evolution),
    fit (fit the potentials to stress-strain records or Q^-1(f) data: NNLS, discrepancy principle),
    examples (synthetic data sets with a known truth for gsmq.fit),
    poro, cracks, squirt, fabric, observation, bulk_mechanisms, texture (Paper-2 bulk attenuation),
    fielddata (Paper-2 field data: NZ-wide Q models, Butler 2025 spectra, censored ML fits).
"""
from .core import GSMModel, is_spd
from .models import (MaxwellModel, StandardLinearSolid, BurgersModel,
                     AndradeModel, ExtendedBurgersModel, SquirtFlowModel, MesoscopicFlowModel)
from .materials import OlivineModel, OlivineJF10, MushJF10, MushModel, BackstressModel, OLIVINE_DEFAULTS
from .dislocation import DislocationCreep, DISLOCATION_OLIVINE
from .scam import SCAMModel, SCAM_WESTERLY, SCAM_DARLEY_DALE
from .bipotential import (NonAssociativeGSM, ArmstrongFrederick,
                          run_scam_bipotential, run_dislocation_bipotential)
from .druckerprager import DruckerPrager
from . import bipotential_solver
from .scaling import arrhenius_shift, grainsize_shift, water_shift
from .mixing import (series_mechanisms, parallel_mechanisms, loss_decomposition, CoactiveGSM, voigt, reuss,
                     hashin_shtrikman, Qinv_of, melt_contiguity, melt_skeleton_factor,
                     crack_density_modulus)
from .learned import ICNNSpectrum, fit_admissible_spectrum, fit_arrhenius_spectrum
from . import vbr_bridge, vbr_reference          # VBR-calculator comparison submodules
from .rheology_library import (KelvinVoigtModel, AndradeCreepModel, SundbergCooperModel, ColeModel,
                               IsotropicGSM, bulk_maxwell, bulk_sls, pseudo_andrade_maxwell,
                               powerlaw_tangent_maxwell, composite_tangent_maxwell, kk_storage_from_loss)
from .models import creep_function, relaxation_function
from . import rheology_library

__version__ = "2.0.0.dev0"

import numpy as _np


def Q_spectrum(model, f_min=1e-4, f_max=1e2, nf=400):
    """Return (f, Q^{-1}(f)) over a log frequency grid [Hz]."""
    f = _np.logspace(_np.log10(f_min), _np.log10(f_max), nf)
    return f, model.Qinv(2 * _np.pi * f)


from . import thermometry, poro, cracks, observation, squirt, fabric, bulk_mechanisms, texture  # noqa: E402
from . import inversion, fielddata  # noqa: E402
from . import readouts, linearise, composite, fit, examples  # noqa: E402

__all__ = ["GSMModel", "is_spd", "MaxwellModel", "StandardLinearSolid", "BurgersModel",
           "AndradeModel", "ExtendedBurgersModel", "SquirtFlowModel", "MesoscopicFlowModel",
           "OlivineModel", "OlivineJF10", "MushJF10", "MushModel", "BackstressModel", "OLIVINE_DEFAULTS",
           "DislocationCreep", "DISLOCATION_OLIVINE",
           "SCAMModel", "SCAM_WESTERLY", "SCAM_DARLEY_DALE",
           "NonAssociativeGSM", "ArmstrongFrederick", "DruckerPrager",
           "run_scam_bipotential", "run_dislocation_bipotential",
           "arrhenius_shift", "grainsize_shift", "water_shift", "Q_spectrum",
           "series_mechanisms", "parallel_mechanisms", "loss_decomposition", "CoactiveGSM", "voigt", "reuss",
           "hashin_shtrikman", "Qinv_of", "melt_contiguity", "melt_skeleton_factor",
           "crack_density_modulus",
           "ICNNSpectrum", "fit_admissible_spectrum", "fit_arrhenius_spectrum",
           "vbr_bridge", "vbr_reference", "thermometry", "poro", "cracks", "observation",
           "squirt", "fabric", "bulk_mechanisms", "texture", "inversion", "fielddata", "__version__",
           "KelvinVoigtModel", "AndradeCreepModel", "SundbergCooperModel", "ColeModel",
           "IsotropicGSM", "bulk_maxwell", "bulk_sls", "pseudo_andrade_maxwell",
           "powerlaw_tangent_maxwell", "composite_tangent_maxwell", "kk_storage_from_loss",
           "creep_function", "relaxation_function", "rheology_library"]
