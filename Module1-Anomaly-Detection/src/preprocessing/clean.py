from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def regularize(
    df: pd.DataFrame, step: pd.Timedelta | None = None, max_gap_steps: int = 3
) -> pd.DataFrame:
    """Regular time grid. Gaps <= max_gap_steps are linearly interpolated (flag 'interpolated'=True).
    Longer gaps stay NaN and flagged 'gap'=True (never hidden).

    step=None -> median sampling interval. Input rows that do not fall exactly on the grid
    are dropped and counted in out.attrs['n_offgrid_dropped'] (also logged).
    """
    if step is None:
        step = df.index.to_series().diff().median()
    grid = pd.date_range(df.index[0], df.index[-1], freq=step)
    out = df[["value"]].astype(float).reindex(grid)
    out.index.name = df.index.name

    n_offgrid = int(len(df) - out["value"].notna().sum() + df["value"].isna().sum())
    if n_offgrid:
        log.warning("regularize: %d rows not on the %s grid were dropped", n_offgrid, step)

    miss = out["value"].isna()
    run_id = miss.ne(miss.shift(fill_value=False)).cumsum()
    run_len = miss.groupby(run_id).transform("sum")  # length of each missing run
    short = miss & (run_len <= max_gap_steps)

    filled = out["value"].interpolate(method="time", limit_area="inside")
    interpolated = short & filled.notna()  # leading/trailing NaN cannot be interpolated
    out.loc[interpolated, "value"] = filled[interpolated]
    out["interpolated"] = interpolated
    out["gap"] = miss & ~interpolated

    out.attrs["step"] = step
    out.attrs["n_offgrid_dropped"] = n_offgrid
    return out


def gap_report(df: pd.DataFrame) -> dict:
    """Counts for notebooks/README: how many rows were interpolated or are in gaps."""
    gap = df["gap"]
    seg = gap.ne(gap.shift(fill_value=False)).cumsum()
    seg_len = gap.groupby(seg).sum()[gap.groupby(seg).first()]  # lengths of gap segments only
    n = len(df)
    return {
        "n_rows": n,
        "n_interpolated": int(df["interpolated"].sum()),
        "n_gap": int(gap.sum()),
        "pct_gap": float(gap.mean()) * 100 if n else float("nan"),
        "n_gap_segments": len(seg_len),
        "longest_gap_steps": int(seg_len.max()) if len(seg_len) else 0,
    }