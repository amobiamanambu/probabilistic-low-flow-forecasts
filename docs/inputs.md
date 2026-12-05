# Local inputs and preparation

The repository includes the analysis and figure programs and a [five-gage example](../examples/five_stations/README.md) with prepared records. The full continental observation archive, gridded meteorology, continental basin manifests, and trained model weights are separate inputs. Supply files locally, either in `inputs/` at the repository root or in a directory set by `SERRA_INPUTS`. Set `SERRA_OUTPUTS` to keep generated results outside the repository. The default is `outputs/`.

## Primary records

| Source | Study use |
|---|---|
| [USGS Water Data for the Nation](https://waterdata.usgs.gov/nwis/dv) | Daily mean streamflow (`00060`) at the USGS stations. Convert discharge to millimetres per day with drainage area. |
| [USGS GAGES-II inventory](https://pubs.usgs.gov/ds/5xx/580/) | Gage location, drainage area, level of disturbance, reference status, ecoregion, and catchment attributes. |
| [gridMET](https://www.climatologylab.org/gridmet.html) | Basin averages of daily precipitation, short-grass reference evapotranspiration, and minimum and maximum temperature. For the study, grid cells were averaged within basin boundaries, with the nearest cell used where required for small basins. |

The daily input is already matched by station and date and uses basin-scale observations. Downloading the public datasets and reproducing that geospatial aggregation is a separate preparation step. Reconstructing the exact paper sample requires the original development and evaluation basin assignments. Selecting a fresh set of basins or downloading a later snapshot may reproduce the method but is a new application. Historical records can be revised by their providers.

## Files for the original evaluation

| Local path relative to `SERRA_INPUTS` | Format and required fields |
|---|---|
| `daily/<GAGE_ID>.csv.gz` | One file per station. Columns `GAGE_ID,date,q_mm_day,pr_mm,pet_mm,tmean_c,snowmelt_risk`. Dates are ISO dates. Discharge, precipitation, and reference evapotranspiration are in mm/day, temperature is in °C, and melt risk is `True`/`False`. |
| `development_basins.csv` | The 192 previously assigned development stations. Columns `GAGE_ID,BFI_AVE,aridity,snow_fraction,log_area,record_years`. The non-neural forecast uses only the station ID. |
| `evaluation_candidates.csv` | The 4,819 candidates, excluding the development basins and those reserved for the separate evaluation. Columns `GAGE_ID,spatial_group,quality_tier,is_reference,BFI_AVE,aridity,snow_fraction,log_area,record_years`. |
| `evaluation_manifest.csv` | The evaluation membership record. Columns `GAGE_ID,status,spatial_group,quality_tier,is_reference,archive_cases,test_cases,q10`. The `screen` command can generate it from the candidates and daily observations. |
| `station_metadata.csv` | Optional coordinates and names for the station map. Columns `GAGE_ID,STANAME,STATE,x_albers_m,y_albers_m`; coordinates use NAD83 / Conus Albers (EPSG:5070). The summary stage can generate station scores without this file. |

Keep leading zeros in station IDs. The flow-quality tiers are denoted `TIER1_HIGH_QUALITY` and `TIER2_ACCEPTABLE_QUALITY`. The paper’s final sample contains 3,907 eligible stations, 659 minimally disturbed reference stations, and 494,674 forecast dates. Daily files for screened-out candidates are needed to rebuild the manifest, but are unnecessary when the original manifest is provided.

## Prepare daily files or rebuild the evaluation manifest

If your local files already use the daily format above, run the input check. Otherwise, the `daily` command accepts one merged, basin-average CSV or CSV.GZ per station. Name the source files by station ID. Supply `q_mm_day`, or supply `q_cfs` and provide `--basin-areas` with a CSV containing `GAGE_ID,area_km2`. Include `pr_mm,pet_mm,tmean_c` or supply `tmin_c,tmax_c` in place of mean temperature. The command uses the study’s degree-day calculation with the −0.4°C and 2.4°C precipitation-phase limits, a melt coefficient of 3 mm/°C/day above 0°C, and the 1 mm prior snow-storage requirement. It writes only the forecast columns.

```bash
python -m analysis.prepare_inputs daily --source /path/to/merged/daily --workers 4
python -m analysis.prepare_inputs screen --workers 4
python -m analysis.prepare_inputs check
```

Use `--replace` with `screen` or `daily` only when rebuilding an existing local file. The screen calculates eligibility from the historical cutoff, observed positive discharge at issue, current dry-weather criteria, complete 120-day observed paths, and the fixed low-flow threshold. It uses the supplied candidate membership and does not use forecast scores to choose stations.

## Using the original study files locally

For a local copy of the original archive, the following source names identify the matching input tables. These may be copied under the portable names above, and path columns in the original tables are ignored.

| Original analysis file | Portable file |
|---|---|
| `candidate_screening_panel.csv` from the low-flow benchmark’s screening panel | `development_basins.csv` |
| `frozen_candidate_population.csv` from the analog ensemble study | `evaluation_candidates.csv` |
| `confirmation_manifest.csv` from its joint analog evaluation | `evaluation_manifest.csv` |
| Per-gage daily files from the continental transition inventory | `daily/<GAGE_ID>.csv.gz` |

The source records, exact basin assignments, and plotting geometry are distinct inputs. The analysis and figure guides identify their expected schemas. Generated files stay local. If the scientific inputs differ from those used in the article, describe the differences when comparing your output with the paper.

## Numerical reproducibility

The original nearest-neighbour implementation is retained. Seasonal climatology uses only two calendar features, so multiple dates can tie at the last retained neighbour. Changes in the nearest-neighbour library or implementation can choose different members at that boundary. In a local replay at the Newaukum River gage, eligibility and the non-climatology scores agreed with the study archive (maximum absolute score difference below 0.00000005). Seasonal-climatology scores could differ on tied dates. Do not require bit-for-bit agreement across operating systems or library versions, and report the environment used for a new evaluation.
