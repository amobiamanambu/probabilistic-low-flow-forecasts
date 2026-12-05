# Reproduce Figures 1–12

Use [the study notebook](../reproduce.ipynb) to run the analyses and figures in order. Each figure has a standalone plotting script, using the same typography, colors, and layout as the manuscript. The repository contains the plotting code and the shared style. Supply local inputs or generate the tables with the scripts below.

```bash
# From the repository root, after setting up the analysis environment
python figures/run_all_figures.py --list-inputs
python figures/run_all_figures.py --figures 2 3 4 6 7 9 10 11 12
python figures/run_all_figures.py
```

PNG, PDF, and SVG go to `outputs/figures/`. The runner takes `--output-dir` to change that location, `--analysis-tables` to point to numerical outputs, and `--tables-dir` for geographic or previously prepared figure tables. By default, the runner reads `outputs/weighted_matching/figure_tables/` and `inputs/figure_tables/`. It stages files temporarily, leaving the source code and inputs untouched.

## Where the tables come from

| Figure | Tables expected by the renderer | Preparation |
| --- | --- | --- |
| 1 · Study basins and design | `study_basin_locations.csv`, `conus_state_boundaries.csv.gz`, `basin_polygon_vertices.csv.gz`, `design_timeline.csv`, `schematic_hydrograph.csv` | Run `prepare_geography.py` for the first three. The renderer writes the illustrative hydrograph and study-design labels from `design_tables.py`. |
| 2 · Three forecast ensembles | `forecast_example_members.csv`, `forecast_example_observed.csv` | Run `export_forecast_example.py` after development parameter selection for USGS gage 12025000, using the 15 July 2020 issue date. |
| 3 · Development results | `validation_surfaces.csv`, `validation_configuration_cells.csv`, `selected_configurations.csv` | Weighted analog analysis, `summarize`. |
| 4 · Forecast score reductions | `primary_evidence_atlas.csv` | Weighted analog analysis, `summarize`. |
| 5 · Gage-level improvements | `conus_station_results.csv`, `conus_boundary_vertices.csv`, `conus_state_boundaries.csv.gz` | Weighted analog analysis, `summarize`, with station metadata. Run `prepare_geography.py` for the boundaries. |
| 6 · Forecast comparison | `baseline_decomposition.csv`, `member_selection_and_weighting.csv` | Weighted analog analysis, `summarize`. |
| 7 · Basin score summaries | `estimand_sensitivity.csv` | Weighted analog analysis, `summarize`. |
| 8 · Named gages and score distributions | `named_gage_repeated_skill.csv`, `station_gain_distributions.csv`, `basin_locations.csv`, `conus_boundary_vertices.csv` | Station bootstrap analysis produces the first two. Run `prepare_geography.py` for the last two. |
| 9 · Newaukum case and reliability | `case_daily.csv`, `case_top_weighted_paths.csv`, `case_window_minimum.csv`, `case_metadata.csv`, `population_occurrence_metrics.csv`, `population_occurrence_reliability.csv` | Occurrence reliability and worked-example analysis. |
| 10 · Neural forecast comparison | `neural_comparisons.csv` | Refit and evaluate the LSTM and MC-LSTM on the study sample. |
| 11 · Low-flow threshold sensitivity | `threshold_sensitivity_scores.csv` | Weighted analog analysis, `summarize`. |
| 12 · Characteristic-weight sensitivity | `ensemble_size_by_characteristic_weight.csv`, `evaluation_paired_comparisons.csv`, `parameter_selection_frequencies.csv` | Weighted analog analysis, `summarize`. |

The analysis scripts write numerical tables with a `figure_NN_` prefix, which the runner recognizes automatically. To use already available figure tables, place them in `--tables-dir/figure_NN/` under the names above. Shared geography can also sit directly in `--tables-dir/`. Place the final neural comparison table under `figure_10/neural_comparisons.csv` if it is outside the numerical output directory. Local tables in numbered directories take precedence when both inputs are present.

Use the full manuscript plot-table set for an archival redraw. See [Figures 1–5](FIGURES_01_TO_05.md) and [Figures 6–12](FIGURES_06_TO_12.md) for panel-level notes.

## Geographic inputs

Install the [optional geography dependencies](requirements.txt) before preparing the map inputs.

The geography preparer uses [USGS GAGES-II](https://doi.org/10.3133/70046617) station points and basin boundaries, the [Census cartographic state boundaries](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html), and the [EPA aggregated ecoregions](https://www.epa.gov/national-aquatic-resource-surveys/aggregated-ecoregions-national-aquatic-resource-surveys). Supply the dissolved basin polygon layer, a 48-state and District of Columbia basemap, and the geographic layers and study manifests used in your run. The renderer uses meter coordinates in NAD83 / Conus Albers (EPSG:5070).

```bash
python figures/prepare_geography.py \
  --gages inputs/geography/gagesII_9322_sept30_2011.shp \
  --basin-polygons inputs/geography/GAGE_II_Basins.shp \
  --states inputs/geography/cb_2025_us_state_20m.zip \
  --ecoregions inputs/geography/Aggr_Ecoregions_2015.shp \
  --evaluation inputs/evaluation_manifest.csv \
  --development inputs/development_basins.csv \
  --separate-experiment inputs/separate_experiment_basins.csv
```

Use `--help` for the required geometry attributes. The three manifest CSVs must contain `GAGE_ID`, `spatial_group`, and `is_reference`. The preparer also writes `inputs/station_metadata.csv`, the coordinates and station names needed by the weighted analog summary. Rebuilding the geography can change the vertices of the state boundaries and which gages have usable basin polygons. Use the archived state-boundary and basin-polygon tables to reproduce those details of Figure 1.

### Geographic and Figure 2 table schemas

| File | Required columns |
| --- | --- |
| `study_basin_locations.csv` | `GAGE_ID, spatial_group, is_reference, study_role, STANAME, STATE, x_albers_m, y_albers_m` |
| `basin_locations.csv` | `GAGE_ID, x_albers_m, y_albers_m, is_reference` |
| `station_metadata.csv` | `GAGE_ID, STANAME, STATE, x_albers_m, y_albers_m` |
| `conus_state_boundaries.csv.gz` | `feature, part, vertex, x, y` |
| `conus_boundary_vertices.csv` | `ecoregion_id, ecoregion_name, part, ring_type, vertex_order, x_albers_m, y_albers_m` |
| `basin_polygon_vertices.csv.gz` | `GAGE_ID, part, vertex, x, y, area_m2` |
| `forecast_example_members.csv` | `forecast, member_rank, day, discharge_mm_day, probability` |
| `forecast_example_observed.csv` | `day, observed_mm_day, threshold_mm_day` |

The two analog ensembles in Figure 2 use the same matched historical dates. Seasonal tracks in a tied nearest-neighbor group can be ordered differently by numerical library versions. The three forecast ensembles keep their probability definitions independent of plotting order.
