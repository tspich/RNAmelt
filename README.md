# rnamelt

[![PyPI](https://img.shields.io/pypi/v/rnamelt.svg)](https://pypi.org/project/rnamelt/)
[![Python versions](https://img.shields.io/pypi/pyversions/rnamelt.svg)](https://pypi.org/project/rnamelt/)
[![License: MIT](https://img.shields.io/pypi/l/rnamelt.svg)](https://github.com/tspich/RNAmelt/blob/main/LICENSE)

Two-state thermodynamic analysis (ΔH, ΔS, ΔG, Tm) of UV-absorbance and
fluorescence RNA / DNA melting curves. One small, dependency-light Python
package that works as a library and as a browser app.

- **Library** — `from rnamelt import SingleCurve, MultiCurves`, typed
  result objects, optional `matplotlib` plotting.
- **Browser** — the same Python pipeline runs client-side via Pyodide: no
  server, no upload. Live demo: <https://tspich.github.io/RNAmelt/>.

Full documentation (browser workflow, settings, standard errors, model):
the [help page](https://tspich.github.io/RNAmelt/help.html).

## Install

```bash
pip install rnamelt                 # base — numpy, pandas, scipy
pip install 'rnamelt[plots]'        # adds matplotlib for rnamelt.plots
```

Requires Python ≥ 3.10.

## Quickstart

```python
import pandas as pd
from rnamelt import SingleCurve, MultiCurves, tm_series

df = pd.read_csv("melt.csv")         # column 0: temperature (°C); then one column per curve
T = df.iloc[:, 0].to_numpy(float)

c = SingleCurve(T, df["sample_1"].to_numpy(float), name="sample_1",
                oligoC=0.5)          # per-strand µM; (A, B) for unequal strands
r  = c.raw_tm()                      # Tm where the mean baseline crosses the data
vh = c.vant_hoff()                   # linear fit of ln K vs 1/T
f  = c.fit()                         # non-linear two-state fit
if f.ok:
    print(f.dH, f.dS, f.dG, f.Tm)    # kcal/mol, kcal/(mol·K), kcal/mol at 37 °C, °C
else:
    print(f.error)

m = MultiCurves([SingleCurve(T, df[col].to_numpy(float), name=col, oligoC=o)
                 for col, o in {"s1": 0.5, "s2": 5.0, "s3": 50.0}.items()])
gf  = m.global_fit()                 # one ΔH / ΔS shared by all curves
cdr = m.conc_dependency()            # 1/Tm vs ln(C_T/f)
cdr.series["fit"].dH                 # one regression per Tm label: raw, vh, fit

# Tms from any other source, with or without curves
cdr = m.conc_dependency(extra_tms={"DSC": {"s1": 44.2, "s2": 48.6, "s3": 53.0}})
s = tm_series(Tm=[44.2, 48.6, 53.0], oligoC=[0.5, 5.0, 50.0], label="DSC")
```

Data and concentration are all a default run needs. Baseline windows are
detected automatically, or give all four:
`SingleCurve(..., fold_low_T=15, fold_high_T=35, unf_low_T=70, unf_high_T=90)`.
`struct_type` is `"heterodimer"` (default), `"homodimer"` or `"monomer"`.

Results are NamedTuples from `rnamelt.results`. A failed analysis is
**returned, not raised**: check `ok`, and `error` says why. Fits also report
`converged`, the starting values used (`seed`) and standard errors
(`SE_dH`, `SE_dS`, `SE_dG`).

Every tunable default lives in one settings class (`SolverSettings`,
`BoundsSettings`, `FitInitSettings`, …). Override it per curve or per call
with a dict:

```python
c = SingleCurve(T, signal, oligoC=0.5, vh={"border": 0.2})
c.fit(bounds_mode="unbounded", strategy="multistart")
```

A fit whose model Tm lies outside the fit window `[fold_low_T, unf_high_T]`
is rejected (`ok=False`). This usually means the fit missed the transition.
For a curve cut before the end of its transition, turn the check off with
`tm_check`. `global_fit` also takes a list of curve names, which skips the
check for those curves only. The web app always applies the check.

A cut curve also has no data to fix its unfolded slope.
`bounds_mode="flat_unfolded"` holds that slope at 0, and
`bounds={"unfolded": (slope, intercept)}` holds the whole unfolded baseline
fixed. Set either on the cut curve only:

```python
cut = SingleCurve(T, signal, oligoC=2.0, name="s4", bounds={"mode": "flat_unfolded"})
cut.fit(tm_check=False)
gf = MultiCurves([*curves, cut]).global_fit(tm_check=["s4"])   # every curve checked except s4
```

`global_fit` solves the shared fit by variable projection by default: it
optimises ΔH and ΔS only and solves each curve's baselines exactly. It gives
the same result as optimising everything together, and is much faster with
many curves. With a robust `solver["loss"]` it falls back to that joint fit.
`algorithm="joint"` or `"projection"` chooses one explicitly.

Plotting (needs `rnamelt[plots]`):

```python
from rnamelt import plots
plots.plot_single(c); plots.plot_multi(gf); plots.plot_concentration(cdr)
```

## Example data

`examples/meltr_DS2_heteroduplex.csv`, loaded by the web app's **Example
data** button, holds nine simulated absorbance melting curves of a two-state
heteroduplex (data set DS2 of `df.test.data`) from
[MeltR](https://github.com/JPSieg/MeltR) (MIT licence, copyright (c) 2022
Jacob Sieg):

> J. P. Sieg, S. J. Arteaga, B. M. Znosko and P. C. Bevilacqua (2023).
> MeltR software provides facile determination of nucleic acid
> thermodynamics. *Biophysical Reports* 3(2):100101.
> <https://doi.org/10.1016/j.bpr.2023.100101>

## License

[MIT](LICENSE).

## Links

- Source: <https://github.com/tspich/RNAmelt>
- Issues: <https://github.com/tspich/RNAmelt/issues>
- Live demo: <https://tspich.github.io/RNAmelt/>
