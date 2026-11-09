import pandas as pd
import pytest

from src.preprocessing.split import drop_anomaly_rows, normal_mask, time_split, windows_in_part

T0 = pd.Timestamp("2014-01-01", tz="UTC")


def _df(n=100):
    idx = pd.date_range(T0, periods=n, freq="5min", name="timestamp")
    return pd.DataFrame({"value": range(n)}, index=idx)


def _t(i):
    return T0 + pd.Timedelta(minutes=5 * i)


def test_split_sizes_order_no_overlap():
    df = _df()
    tr, va, te = time_split(df)
    assert (len(tr), len(va), len(te)) == (60, 20, 20)
    assert tr.index[-1] < va.index[0] < va.index[-1] < te.index[0]
    assert pd.concat([tr, va, te]).index.equals(df.index)  # nothing lost, no shuffle


def test_split_bad_args():
    with pytest.raises(ValueError):
        time_split(_df(), train=0.9, val=0.2)
    with pytest.raises(ValueError):
        time_split(_df().iloc[::-1])


def test_normal_mask_inclusive_and_multiple_windows():
    df = _df(20)
    m = normal_mask(df, [(_t(2), _t(4)), (_t(10), _t(10))])
    assert (~m).to_numpy().nonzero()[0].tolist() == [2, 3, 4, 10]
    assert normal_mask(df, []).all()


def test_drop_anomaly_rows():
    df = _df(20)
    out = drop_anomaly_rows(df, [(_t(5), _t(7))])
    assert len(out) == 17 and _t(6) not in out.index


def test_windows_in_part_and_boundary():
    df = _df()
    tr, va, te = time_split(df)
    w_in_train = (_t(10), _t(15))
    w_cross = (_t(58), _t(62))      # crosses train/val edge (row 60)
    w_in_test = (_t(85), _t(90))
    wins = [w_in_train, w_cross, w_in_test]
    assert windows_in_part(wins, tr) == ([w_in_train], 1)
    assert windows_in_part(wins, va) == ([], 1)
    assert windows_in_part(wins, te) == ([w_in_test], 0)