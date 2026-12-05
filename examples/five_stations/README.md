# Five-station forecast example

This example uses prepared daily records for five U.S. Geological Survey (USGS) gages from the paper's evaluation sample. The gages span five study ecoregions and include three GAGES-II reference basins and two other basins. They illustrate the forecast calculations with a manageable set of records. Their results do not estimate continental performance.

| USGS gage | Location | Study region | GAGES-II reference basin | Evaluation issue dates |
| :-- | :-- | :-- | :--: | --: |
| [01123000](https://waterdata.usgs.gov/monitoring-location/USGS-01123000/) | Little River near Hanover, Connecticut | Northeast | Yes | 110 |
| [02472000](https://waterdata.usgs.gov/monitoring-location/USGS-02472000/) | Leaf River near Collins, Mississippi | Southeast Plains | Yes | 140 |
| [05454300](https://waterdata.usgs.gov/monitoring-location/USGS-05454300/) | Clear Creek near Coralville, Iowa | Central Plains | No | 145 |
| [10020300](https://waterdata.usgs.gov/monitoring-location/USGS-10020300/) | Bear River below Reservoir, near Woodruff, Utah | Western Xeric | No | 118 |
| [12025000](https://waterdata.usgs.gov/monitoring-location/USGS-12025000/) | Newaukum River near Chehalis, Washington | Western Mountains | Yes | 98 |

The Bear River gage's USGS name refers to nearby Woodruff, Utah. Its GAGES-II station coordinates are in Wyoming. Newaukum River is the gage used in Figure 2 of the manuscript.

## Included files

- `daily/<GAGE_ID>.csv.gz` contains one row per calendar day from 1980 through 2025. The station identifiers keep their leading zeros. Blank fields are retained where the prepared inputs lack an observation.
- `evaluation_manifest.csv` gives the historical archive and evaluation forecast counts, reference status, and normalized low-flow threshold (`q10`) for each gage. The date cutoffs, issue-date criteria, and quality requirements match the study.
- `station_metadata.csv` gives station names and locations. Coordinates are in NAD83 / Conus Albers (EPSG:5070), in metres. The short display names are for figures.

Daily discharge originates from [USGS Water Data for the Nation](https://waterdata.usgs.gov/nwis/dv) and is expressed as runoff depth using drainage areas from [GAGES-II](https://doi.org/10.3133/70046617). Daily precipitation, short-grass reference evapotranspiration, and mean temperature are basin averages from [gridMET](https://www.climatologylab.org/gridmet.html). The snowmelt indicator was derived from precipitation and air temperature with the study's degree-day method. The [input guide](../../docs/inputs.md) describes the fields and preparation.

Open the [driver notebook](../../reproduce.ipynb) from the repository root to run the five stations using the selected study parameters. The example uses the evaluation basins only and does not repeat parameter selection, the continental bootstrap, or neural retraining.

## Run and inspect the example

From the repository root, after installing `requirements.txt`:

```bash
python examples/run_five_stations.py --workers 2
python figures/run_all_figures.py --figures 2 --analysis-tables outputs/five_stations --output-dir outputs/five_stations/figures
```

The output directory, `outputs/five_stations/` by default, contains `scores.csv` with the study evaluator’s station scores and `score_reductions.csv` with paired comparisons against seasonal climatology and the equal-weight analog ensemble. The Newaukum case also produces tables for the forecast members and observations on 15 July 2020. To evaluate your own prepared records, use `--inputs path/to/my_inputs --output outputs/my_gages`, supplying `evaluation_manifest.csv` and `daily/<GAGE_ID>.csv.gz` in the same layout as this example. Use `--skip-newaukum-example` if your Newaukum records do not include the documented issue date.
