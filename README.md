# Probabilistic long-range low-flow forecasts

Research code for **Probabilistic Long-Range Forecasts of Low-Flow Occurrence, Timing, Persistence, and Severity**, by Amobichukwu C. Amanambu.

The study evaluates whether an analog ensemble of historical streamflow sequences can improve forecasts of five related characteristics of low-flow events over 30–120 days. The comparison includes seasonal climatology and an equal-weight analog ensemble, with a separate analysis of minimally disturbed reference basins.

## Get started

Use Python 3.12 or a newer release supported by the packages you install, in a dedicated environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab reproduce.ipynb
```

Open [`reproduce.ipynb`](reproduce.ipynb) to check the setup and run each analysis from the notebook. Forecasting, scoring, and plotting are implemented in the Python scripts. For the optional LSTM and MC-LSTM comparisons, install [`requirements-neural.txt`](requirements-neural.txt) in the same environment.

| Stage | What the scripts produce |
| --- | --- |
| Select and evaluate the analog ensemble | Development-period parameter scores, evaluation scores, and sensitivity to thresholds and characteristic weights |
| Verify individual gages | Paired water-year bootstrap intervals and false-discovery-rate adjustments |
| Examine example forecasts and discharge scaling | Probability calibration, a named-gage forecast, and sensitivity to discharge normalization |
| Run the neural comparison | Standard and mass-conserving LSTM forecasts evaluated against the selected analog ensemble |
| Regenerate figures | The 12 study figures rendered with the original plotting style |

## Inputs and computational scope

See the [input guide](docs/inputs.md) for the expected daily records and basin-selection files. Original source data come from [USGS Water Data for the Nation](https://waterdata.usgs.gov/nwis), [GAGES-II](https://doi.org/10.3133/70046617), and [gridMET](https://www.climatologylab.org/gridmet.html). Reproducing the published values requires the study's prepared input records and basin memberships. Figure context inputs are described in the [figure guide](figures/README.md).

The continental evaluation uses 3,907 basins, including 659 minimally disturbed reference basins, and four lead times (30, 60, 90, and 120 days). It reads data from local inputs and writes intermediate and final results to local outputs. The notebook starts with calculation stages disabled so that opening or checking it does not trigger the full analysis.

## Cite this software

See [`CITATION.cff`](CITATION.cff) for software citation metadata. Cite the version or commit used in analyses.

**Research topics:** hydrology, streamflow forecasting, low-flow forecasting, hydrological drought, probabilistic forecasting, seasonal forecasting, nearest-neighbor analog ensembles, and forecast verification. GitHub repository settings are recorded in [`docs/github-metadata.json`](docs/github-metadata.json).
