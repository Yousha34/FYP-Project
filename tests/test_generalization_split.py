
import json

import numpy as np
import pandas as pd
import pytest

from src.experiments.generalization import (
    build_split,
    load_split,
    read_source_keys,
    save_split,
    series_table,
    split_hash,
)

T0 = pd.Timestamp("2014-01-01", tz="UTC")
SOURCE = ["catA/a0.csv"]
WIN = [["2014-01-01 05:00:00.000000", "2014-01-01 06:00:00.000000"]]


def _csv(root, key, n=2500, freq="5min"):
    path = root / "data" / key
    path.parent.mkdir(parents=True, exist_ok=True)

    idx = pd.date_range(T0, periods=n, freq=freq)

    pd.DataFrame({
        "timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "value": np.arange(n) % 7,
    }).to_csv(path, index=False)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "nab"
    labels = {}

    plain = (
        ["catA/a0.csv"]
        + [f"catA/a{i}.csv" for i in range(1, 6)]
        + [f"catB/b{i}.csv" for i in range(1, 5)]
        + ["catC/c1.csv"]
    )

    for key in plain:
        _csv(r, key)
        labels[key] = WIN

    _csv(r, "catD/d1.csv", n=500)
    labels["catD/d1.csv"] = WIN

    _csv(r, "catD/d2.csv", freq="60min")
    labels["catD/d2.csv"] = WIN

    _csv(r, "catD/d3.csv")
    # No key in labels JSON: unlabelled series.

    # Jitter series: odd-indexed timestamps shifted by 100 seconds.
    idx = pd.date_range(T0, periods=2501, freq="5min")

    idx = idx.where(
        np.arange(2501) % 2 == 0,
        idx + pd.Timedelta(seconds=100),
    )

    (r / "data" / "catE").mkdir(parents=True)

    pd.DataFrame({
        "timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "value": np.arange(2501) % 7,
    }).to_csv(r / "data" / "catE" / "e1.csv", index=False)

    labels["catE/e1.csv"] = WIN

    # Save labels after adding all labelled series.
    (r / "labels").mkdir()

    (r / "labels" / "combined_windows.json").write_text(
        json.dumps(labels)
    )

    return r


def test_series_table_flags_and_reasons(root):
    t = series_table(root, SOURCE).set_index("key")

    assert t.loc["catA/a0.csv", "reason"].startswith("source")

    assert "rows" in t.loc["catD/d1.csv", "reason"]

    assert "interval" in t.loc["catD/d2.csv", "reason"]

    assert "off the" in t.loc["catE/e1.csv", "reason"]

    assert t.loc["catE/e1.csv", "offgrid_frac"] > 0.3

    assert "catD/d3.csv" not in t.index

    assert int(t["eligible"].sum()) == 5 + 4 + 1


def test_split_is_deterministic_disjoint_and_complete(root):
    a = build_split(root, SOURCE)
    b = build_split(root, SOURCE)

    assert a == b

    sel = set(a["selection"])
    hold = set(a["holdout"])

    assert not sel & hold

    assert "catA/a0.csv" not in sel | hold

    assert sel | hold == (
        {f"catA/a{i}.csv" for i in range(1, 6)}
        | {f"catB/b{i}.csv" for i in range(1, 5)}
        | {"catC/c1.csv"}
    )

    assert set(a["excluded"]) == {
        "catD/d1.csv",
        "catD/d2.csv",
        "catE/e1.csv",
    }


def test_split_is_stratified_by_category(root):
    s = build_split(root, SOURCE)

    for cat, n in (("catA", 5), ("catB", 4)):
        n_sel = sum(k.startswith(cat) for k in s["selection"])
        n_hold = sum(k.startswith(cat) for k in s["holdout"])

        assert n_sel + n_hold == n
        assert n_sel >= 1
        assert n_hold >= 1
        assert abs(n_sel - n_hold) <= 1


def test_hash_depends_on_seed(root):
    assert (
        build_split(root, SOURCE, seed=1)["sha256"]
        != build_split(root, SOURCE, seed=2)["sha256"]
    )


def test_save_load_roundtrip_and_no_overwrite(root, tmp_path):
    s = build_split(root, SOURCE)

    p = save_split(
        s,
        base=tmp_path / "gen",
        name="s1",
    )

    loaded = load_split(p)

    assert loaded["selection"] == s["selection"]
    assert loaded["sha256"] == s["sha256"]

    with pytest.raises(FileExistsError):
        save_split(
            s,
            base=tmp_path / "gen",
            name="s1",
        )


def test_tampered_split_is_rejected(root, tmp_path):
    s = build_split(root, SOURCE)

    p = save_split(
        s,
        base=tmp_path / "gen",
        name="s1",
    )

    d = json.loads(p.read_text(encoding="utf-8"))

    d["holdout"].append(d["selection"].pop())

    p.write_text(
        json.dumps(d),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_split(p)

    assert split_hash(s) == s["sha256"]


def test_read_source_keys_accepts_both_forms(tmp_path):
    p = tmp_path / "sel.yaml"

    p.write_text(
        "series:\n"
        "  - a/b.csv\n"
        "  - key: c/d.csv\n",
        encoding="utf-8",
    )

    assert read_source_keys(p) == [
        "a/b.csv",
        "c/d.csv",
    ]
