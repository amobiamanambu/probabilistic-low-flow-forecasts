"""Figure 1's study-design labels and deliberately illustrative hydrograph."""

import csv
from pathlib import Path

HYDROGRAPH = (
    (1, 1.35), (5, 1.44), (11, 1.31), (16, 1.16), (19, 1.00),
    (24, 0.83), (30, 0.72), (34, 0.79), (38, 0.88), (44, 1.00),
    (48, 1.15), (52, 1.23), (57, 1.11), (62, 1.00), (67, 0.86),
    (72, 0.72), (76, 0.59), (81, 0.69), (87, 0.80), (91, 0.89),
    (95, 1.00), (101, 1.16), (106, 1.31), (113, 1.39), (120, 1.26),
)
TIMELINE = (
    ("Neural training", 2010, 2013, 12924, 182),
    ("Analog parameter selection", 2014, 2015, 5570, 187),
    ("Neural model selection", 2014, 2015, 5489, 182),
    ("Independent evaluation", 2016, 2025, 494674, 3907),
)


def write_design_table(path: Path) -> bool:
    """Write one known illustration/design table, returning false for other names."""
    if path.name == "design_timeline.csv":
        columns = ("stage", "first_year", "last_year", "n_forecasts", "n_basins")
        rows = TIMELINE
    elif path.name == "schematic_hydrograph.csv":
        columns = ("day", "illustrative_discharge", "low_flow_threshold")
        rows = [(day, q, 1.00) for day, q in HYDROGRAPH]
    else:
        return False
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return True
