# Revised Figures 1–5

Use [the figure runner](README.md), which reads local input tables and exports each figure as PNG, PDF, and SVG.

## Figure 1

The development panel has 192 basins. The separate experiment used a panel of 216 basins selected for an earlier external evaluation of multi-month minimum-flow forecasts. These two panels and the 3,907 evaluation basins are disjoint. All 4,315 gage identifiers resolve to GAGES-II coordinates in the NAD83 Albers projection. The evaluation basins include 659 minimally disturbed reference basins. Catchment polygons are used for evaluation basins where available, with gage symbols otherwise. Gage symbols identify the development panel and the panel reserved for the separate experiment.

The geographic outline layer and the evaluation strata are distinct. State boundaries are used for geographic context. The `spatial_group` field contains the basin assignments used in the analysis, based on the GAGES-II `AGGECOREGION` basin attribute. The evaluation groups are Northeast (372), Eastern Highlands (509), Southeast Coastal Plain (158), Southeast Plains (738), Central Plains (649), Mixed Wood Shield (59), West Plains (338), Western Mountains (871), and Western Xeric (213). The geography preparer uses the basin manifests and geospatial input layers.

The illustrative hydrograph shows two complete below-threshold episodes, first onset, cumulative duration spanning both episodes, cumulative deficit as the sum of shaded areas, and a minimum in the interior of the record. Its arbitrary discharge units avoid implying that the basin-specific Q10 has a universal numerical value. The timing panel distinguishes 12,924 neural training forecasts from 182 development basins, 5,489 neural model-selection forecasts from 182 basins, 5,570 analog parameter-selection forecasts from 187 basins, and 494,674 evaluation forecasts at basins outside the development panel.

## Figures 2–5

- Figure 2 shows how seasonal climatology, the equal-weight analog ensemble, and the selected analog ensemble are built from eligible historical dates at each basin. The three panels show the observed and ensemble discharge for the 15 July 2020 Newaukum River forecast, using the supplied CSV inputs. Panels (a) and (b) show all 101 members. Panel (c) shows the 40 members with positive probability.
- Figure 3 labels the plotted gains as validation results. The selected parameters come from the archived development table instead of being restated as constants in the plotting code.
- Figure 4 retains the original two-row layout. Capped 95% confidence intervals are drawn for both basin sets, both baselines, and each of the five characteristics at all four horizons. The markers are separated slightly left and right of the nominal horizon to keep the intervals distinguishable.
- Figure 5 uses larger station symbols at all four horizons. The station grouping and stacked percentages use the original comparisons with the equal-weight analog ensemble.
