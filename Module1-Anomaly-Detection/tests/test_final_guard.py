import pytest

from src.experiments.final_test import check_guards


def test_requires_flag(tmp_path):
    c = tmp_path / "c.yaml"
    c.write_text("x: 1")
    with pytest.raises(SystemExit):
        check_guards(False, c, tmp_path / "m")


def test_requires_config(tmp_path):
    with pytest.raises(SystemExit):
        check_guards(True, tmp_path / "missing.yaml", tmp_path / "m")


def test_blocks_second_run(tmp_path):
    c = tmp_path / "c.yaml"
    c.write_text("x: 1")
    m = tmp_path / "m"
    m.write_text("done")
    with pytest.raises(SystemExit):
        check_guards(True, c, m)


def test_allows_first_run(tmp_path):
    c = tmp_path / "c.yaml"
    c.write_text("x: 1")
    check_guards(True, c, tmp_path / "m")