"""Typed results returned by `rnamelt.api`.

Every analysis returns a NamedTuple from this module, built directly
from the numeric output of `rnamelt.methods` — there is no intermediate
dict.

    SingleCurve.raw_tm()          -> RawTm
    SingleCurve.vant_hoff()        -> VanHoffFit
    SingleCurve.fit()             -> SingleFit
    MultiCurves.global_fit()      -> GlobalFit      (holds GlobalFitCurve)
    MultiCurves.conc_dependency() -> ConcDepResult  (holds ConcentrationCurve
                                                     and ConcentrationSeries)

Failure convention
------------------
A failed analysis is returned, not raised: `ok` is False, `error` holds
the reason, and every other field keeps its default. Check `ok` before
reading values. One failed step never aborts the others — a monomer has
a usable raw Tm alongside a van't Hoff that reports why it is undefined.

Every result, `GlobalFit` and `ConcDepResult` included, carries `ok`.

Units
-----
    dH         kcal/mol
    dS         kcal/(mol K)
    dG         kcal/mol at 37 C
    Tm         degrees C — ConcentrationCurve.Tm_K(label) gives Kelvin
    SE_*       standard errors, same units as the value; cov_dH_dS in
               kcal²/(mol²·K). None when undefined, SE_note says why
               (it may also carry a caveat alongside values)
    c0         M, total strand concentration
    oligoC     uM, per-strand concentration (strand A when unequal)
    oligoC_B   uM, strand B when the strands are not in equal amounts
    c_eff      M, effective concentration: K(Tm) = 1/c_eff; C_T/4 for a
               heterodimer, C_T for a homodimer, max − min/2 for unequal
               strands. The concentration series regresses 1/Tm vs ln c_eff
    baselines  (slope, intercept), signal units per degree C
"""

from __future__ import annotations
from collections.abc import Mapping, Sequence

from types import MappingProxyType
from typing import NamedTuple, Optional

import numpy as np


class RawTm(NamedTuple):
    ok:       bool                          = False
    error:    Optional[str]                 = None
    Tm:       Optional[float]               = None
    ym:       Optional[np.ndarray]          = None
    base_b:   Optional[tuple[float, float]] = None
    base_ub:  Optional[tuple[float, float]] = None
    base_med: Optional[tuple[float, float]] = None

class VanHoffFit(NamedTuple):
    """Linearised van't Hoff regression (ln K vs 1/T).

    `fit_params` is the `(slope, intercept)` tuple of the linear fit in
    the linearised x-axis (1000/(T-T0)) — multiply by `slope`·x + intercept
    to recover the fitted ln(K) values.
    """
    ok:         bool                          = False
    error:      Optional[str]                 = None
    dH:         Optional[float]               = None
    dS:         Optional[float]               = None
    dG:         Optional[float]               = None
    Tm:         Optional[float]               = None
    t1:         Optional[np.ndarray]          = None
    K:          Optional[np.ndarray]          = None
    xdata:      Optional[np.ndarray]          = None
    ydata:      Optional[np.ndarray]          = None
    fit_params: Optional[tuple[float, float]] = None

    def __repr__(self) -> str:
        if self.ok:
            return (f"VanHoffFit(dH={self.dH}, dS={self.dS}, "
                    f"dG={self.dG}, Tm={self.Tm})")
        return f"VanHoffFit(ok=False, error={self.error})"

class SingleFit(NamedTuple):
    ok:         bool                          = False
    error:      Optional[str]                 = None
    dH:         Optional[float]               = None
    dS:         Optional[float]               = None
    dG:         Optional[float]               = None
    Tm:         Optional[float]               = None
    ym:         Optional[float]               = None
    base_b:     Optional[tuple[float, float]] = None
    base_ub:    Optional[tuple[float, float]] = None
    base_med:   Optional[tuple[float, float]] = None
    curve_fit:  Optional[np.ndarray]          = None
    converged:  bool                          = True   # False: stopped at max_nfev
    # Starting values actually used: {"dH", "dS", "dH_from", "dS_from"},
    # *_from in {"user", "vh", "fallback", "multistart"}.
    seed:       Optional[dict]                = None
    # Standard errors from s²·(JᵀJ)⁻¹ at the solution (measurement noise only)
    SE_dH:      Optional[float]               = None
    SE_dS:      Optional[float]               = None
    SE_dG:      Optional[float]               = None
    SE_Tm:      Optional[float]               = None
    cov_dH_dS:  Optional[float]               = None
    SE_note:    Optional[str]                 = None

    def __repr__(self) -> str:
        if self.ok:
            return (f"SingleFit(dH={self.dH}, dS={self.dS}, "
                f"dG={self.dG}, Tm={self.Tm}"
                + ("" if self.converged else ", converged=False") + ")")
        return f"SingleFit(ok=False, error={self.error})"

class GlobalFitCurve(NamedTuple):
    """One curve inside a shared-ΔH/ΔS joint fit — baselines stay per-curve."""
    name:       str
    oligoC:     Optional[float]               = None
    c0:         Optional[float]               = None
    Tm:         Optional[float]               = None
    base_b:     Optional[tuple[float, float]] = None
    base_ub:    Optional[tuple[float, float]] = None
    base_med:   Optional[tuple[float, float]] = None
    fit:        Optional[np.ndarray]          = None
    T_used:     Optional[np.ndarray]          = None
    signal:     Optional[np.ndarray]          = None
    signal_all: Optional[np.ndarray]          = None
    oligoC_B:   Optional[float]               = None    # strand B (uM) if unequal
    c_eff:      Optional[float]               = None    # M, K(Tm) = 1/c_eff

class GlobalFit(NamedTuple):
    """Return value of `MultiCurves.global_fit()` — one ΔH/ΔS for all curves."""
    ok:      bool                     = False
    dH:      Optional[float]          = None      # kcal/mol
    dS:      Optional[float]          = None      # kcal/(mol·K)
    dG:      Optional[float]          = None      # kcal/mol at 37 °C
    T_used:  Sequence[np.ndarray]     = ()      # one window per curve
    curves:  Sequence[GlobalFitCurve] = ()
    error:   Optional[str]            = None
    converged: bool                   = True   # False: stopped at max_nfev
    seed:      Optional[dict]         = None   # see SingleFit.seed
    # Standard errors from s²·(JᵀJ)⁻¹ at the solution (measurement noise only)
    SE_dH:     Optional[float]        = None
    SE_dS:     Optional[float]        = None
    SE_dG:     Optional[float]        = None
    cov_dH_dS: Optional[float]        = None
    SE_note:   Optional[str]          = None

    def __repr__(self) -> str:
        if self.error:
            return f"GlobalFit(error={self.error})"
        return (f"GlobalFit(dH={self.dH}, dS={self.dS}, "
            f"dG={self.dG}, curves=GlobalFitCurve({len(self.curves)}, "
            f"oligoC={[c.oligoC for c in self.curves]}, "
            f"Tm_fit={[c.Tm for c in self.curves]}))")

class ConcentrationCurve(NamedTuple):
    """One curve in a concentration series, with its Tm from every source.

    ``Tm`` maps a label to the Tm in °C (None if that source failed):
    "raw", "vh" and "fit" from the analyses, then any ``extra_tms`` labels
    of ``conc_dependency``. ``Tm_K(label)`` gives it in Kelvin, which is
    what the 1/Tm regression consumes.
    """
    name:       str
    oligoC:     Optional[float]               = None
    c0:         Optional[float]               = None
    Tm:         Mapping[str, Optional[float]] = MappingProxyType({})
    lnCT:       Optional[float]               = None
    T_used:     Optional[np.ndarray]          = None
    signal:     Optional[np.ndarray]          = None
    signal_all: Optional[np.ndarray]          = None
    base_b:     Optional[tuple[float, float]] = None
    base_ub:    Optional[tuple[float, float]] = None
    oligoC_B:   Optional[float]               = None    # strand B (uM) if unequal
    c_eff:      Optional[float]               = None    # M; lnCT = ln(c_eff)
    converged:  Optional[bool]                = None    # fit stopped before max_nfev; None if no fit

    def Tm_K(self, label: str) -> Optional[float]:
        """Tm in Kelvin for ``label``; None if missing or not finite."""
        from rnamelt import constants
        T_C = self.Tm.get(label)
        if T_C is None or not np.isfinite(T_C):
            return None
        return float(T_C - constants.T0)

class ConcentrationSeries(NamedTuple):
    """1/Tm vs ln(C_T/f) linear regression for one Tm source; ``method`` is
    its label ("raw", "vh", "fit", or a user label)."""
    method:      str
    ok:          bool                 = False
    error:       Optional[str]        = None
    n:           Optional[int]        = None
    dH:          Optional[float]      = None
    dS:          Optional[float]      = None
    dG:          Optional[float]      = None
    r_squared:   Optional[float]      = None
    slope:       Optional[float]      = None
    intercept:   Optional[float]      = None
    ln_ct:       Optional[np.ndarray] = None
    inv_tm:      Optional[np.ndarray] = None
    ln_ct_line:  Optional[np.ndarray] = None
    inv_tm_line: Optional[np.ndarray] = None
    # Standard errors from the scatter about the line (need n >= 3)
    SE_dH:       Optional[float]      = None
    SE_dS:       Optional[float]      = None
    SE_dG:       Optional[float]      = None
    cov_dH_dS:   Optional[float]      = None
    SE_note:     Optional[str]        = None

class ConcDepResult(NamedTuple):
    """Return value of `MultiCurves.conc_dependency()`. ``ok`` is True when
    at least two curves gave a usable Tm. ``series`` maps each Tm label
    ("raw", "vh", "fit", then the ``extra_tms`` labels) to its regression,
    each with its own ``ok`` / ``error``."""
    ok:                 bool                           = False
    struct_type:        str                            = "heterodimer"
    self_complementary: bool                           = False
    per_curve:          Sequence[ConcentrationCurve]   = ()
    skipped:            Sequence[dict]                 = ()
    series:             Mapping[str, ConcentrationSeries] = MappingProxyType({})
    error:              Optional[str]                  = None

    def __repr__(self) -> str:
        if self.error:
            return f"ConcDepResult(error={self.error})"
        return (f"ConcDepResult(struct_type={self.struct_type}, "
            f"self_complementary={self.self_complementary}, "
            f"per_curve=ConcentrationCurve({len(self.per_curve)}, "
            f"oligoC={[c.oligoC for c in self.per_curve]}, "
            f"Tm={[dict(c.Tm) for c in self.per_curve]}), "
            f"series={list(self.series)})")


