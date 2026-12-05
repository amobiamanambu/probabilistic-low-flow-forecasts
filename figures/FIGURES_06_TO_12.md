# Revised Figures 6–12

**Figure 6.** Score reductions are measured against seasonal climatology.
The gray or hatched bar marks the score for 101 equally weighted, state-matched
and rescaled analogs. The black circle marks the selected 40-member
distance-weighted forecast. The open square holds weights equal and retains
the nearest 40 members. The open diamond retains all 101 members and weights
them by distance, using the same distance normalization and weighting
parameter as the 40-member forecast. The arrow measures the combined
change from retaining fewer members and weighting them by distance. The
intervals and additional paired comparisons are in
the generated `figure_06_member_selection_and_weighting.csv`.

**Figure 7.** Filled circles show the score reduction calculated from
the ratio of mean scores across basins. Open circles show the corresponding
average of basin-level ratios. The bars show the percentage of basins with
lower scores. Both panels use the equal-weight analog ensemble as the
benchmark. The bars start at the half-of-basins reference.

**Figure 8.** The tile columns for each event characteristic are ordered
30, 60, 90, and 120 days. The darker shades mark differences supported by the
water-year bootstrap interval and false-discovery-rate-adjusted test. The
counts report the number of comparisons with lower scores and the number with
supported improvement out of 20. The curves show the distribution of
observed gage-level score reductions. Gages with undefined relative score
reductions are omitted from the curves only.

**Figure 9.** The Newaukum River example shows how occurrence probability and
minimum discharge change as the window lengthens. It was chosen because its
120-day occurrence probability was closest to 0.5 before consulting the
observed outcome. The lower panels also show population-level occurrence
frequency and reliability for all forecasts.

**Figure 10.** The comparator in every panel is the selected 40-member
distance-weighted analog forecast. Each neural model uses the same 40
historical members. Filled markers indicate a 95% paired bootstrap interval
that excludes zero. Open markers indicate an interval that includes zero.
The two models were refit with historical temperature imputation and discharge
record lengths, then reevaluated on the original forecast dates. The Figure 10
CSV contains the corrected comparisons.

**Figure 11.** The low-flow threshold sensitivity uses fixed forecast parameters. Each alternative threshold is scored on dates when issue-day discharge exceeded both it and the original threshold.

**Figure 12.** The upper panel shows the ensemble sizes selected when the five characteristics receive different weights in development. The two lower panels show how the alternative sizes compare with the selected 40-member forecast in all basins and in reference basins.
