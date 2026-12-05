# Probabilistic long-range low-flow forecasts

Research code for **Probabilistic Long-Range Forecasts of Low-Flow Occurrence, Timing, Persistence, and Severity**, by Amobichukwu C. Amanambu.

The study evaluates whether an analog ensemble of historical streamflow sequences can improve forecasts of five related characteristics of low-flow events over 30–120 days. The comparison includes seasonal climatology and an equal-weight analog ensemble, with a separate analysis of minimally disturbed reference basins.

![Manuscript Figure 2. Forecast construction and Newaukum River hydrographs for seasonal climatology, the equal-weight analog ensemble, and the selected analog ensemble](docs/assets/figure-02-forecast-construction.png)

*Figure 2 from the manuscript. Forecasts for Newaukum River near Chehalis, Washington, issued on 15 July 2020. The driver notebook redraws this figure using the [bundled sample records](examples/five_stations/README.md).*

## Get started

Use Python 3.12 or a newer release supported by the packages you install, in a dedicated environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab reproduce.ipynb
```

Open [`reproduce.ipynb`](reproduce.ipynb) and choose **Run All** to evaluate the five bundled gages. The notebook calls the research scripts and displays results. After installing the packages, the example runs on local files without downloading data. You can also run it from a shell:

```bash
python examples/run_five_stations.py --workers 2
```

The example applies the study’s selected parameters to season-only and state-matched forecasts and calculates scores at all four horizons. To try different gages, supply your own daily files and evaluation manifest with `--inputs`. See the [sample guide](examples/five_stations/README.md) for the input columns and output files. For the optional LSTM and MC-LSTM comparisons, install [`requirements-neural.txt`](requirements-neural.txt).

| Stage | What the scripts produce |
| --- | --- |
| Select and evaluate the analog ensemble | Development-period parameter scores, evaluation scores, and sensitivity to thresholds and characteristic weights |
| Verify individual gages | Paired water-year bootstrap intervals and false-discovery-rate adjustments |
| Examine example forecasts and discharge scaling | Probability calibration, a named-gage forecast, and sensitivity to discharge normalization |
| Run the neural comparison | Standard and mass-conserving LSTM forecasts evaluated against the selected analog ensemble |
| Regenerate figures | The 12 study figures rendered with the original plotting style |

## Inputs and computational scope

See the [input guide](docs/inputs.md) for the expected daily records and basin-selection files. Original source data come from [USGS Water Data for the Nation](https://waterdata.usgs.gov/nwis), [GAGES-II](https://doi.org/10.3133/70046617), and [gridMET](https://www.climatologylab.org/gridmet.html). Reproducing the published values requires the study's prepared input records and basin memberships. Figure context inputs are described in the [figure guide](figures/README.md).

The continental evaluation uses 3,907 basins, including 659 minimally disturbed reference basins, and four lead times (30, 60, 90, and 120 days). It reads data from local inputs and writes intermediate and final results to local outputs. The notebook runs the five-station example by default. The continental evaluation and neural comparison require their own inputs and must be enabled separately.

## Cite this software

See [`CITATION.cff`](CITATION.cff) for software citation metadata. Cite the version or commit used in analyses.

**Research topics:** hydrology, streamflow forecasting, low-flow forecasting, hydrological drought, probabilistic forecasting, seasonal forecasting, nearest-neighbor analog ensembles, and forecast verification. GitHub repository settings are recorded in [`docs/github-metadata.json`](docs/github-metadata.json).
