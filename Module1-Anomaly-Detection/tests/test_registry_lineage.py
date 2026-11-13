import hashlib
import json

import pytest

from src.learning.registry import (
    RegistryError,
    activate,
    check_lineage,
    lineage_table,
    list_versions,
    promote_version,
    read_active,
    read_active_log,
    read_meta,
    rollback_active,
    save_version,
    version_dir,
)


def _tree(run_dir):
    return {str(p.relative_to(run_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((run_dir / "registry").rglob("*")) if p.is_file()}


@pytest.fixture
def run(tmp_path):
    """v1 champion, v2 champion (parent 1, active), v3 rejected challenger (parent 2)."""
    rd = tmp_path / "run"
    rd.mkdir()
    for v, parent, champ in ((1, None, True), (2, 1, True), (3, 2, False)):
        save_version(rd, v, {"syn/x.csv": {"weights": [v]}}, {
            "version": v, "parent_version": parent, "n_train_chunks": v,
            "became_champion": champ, "decision": "accepted" if champ else "rejected",
            "reason": f"gate result of v{v}", "feedback": None})
    activate(rd, 2, action="run_end", reason="final champion of the run")
    return rd


GOOD = {"passed": True, "reason": "F1 not worse, false alarms within limit",
        "validation_chunk": 4}


def test_versions_record_hashes_and_the_lineage_is_consistent(run):
    meta = read_meta(run, 2)
    assert list(meta["artifacts"]) == ["syn__x.csv.joblib"]
    assert check_lineage(run) == []
    t = lineage_table(run).set_index("version")
    assert t.loc[2, "state"] == "active" and t.loc[1, "state"] == "was champion"
    assert t.loc[3, "state"] == "not promoted" and t.loc[3, "parent_version"] == 2


def test_promotion_changes_only_the_active_reference_and_is_logged(run):
    before = _tree(run)
    promote_version(run, 3, GOOD)
    assert read_active(run) == 3 and _tree(run) == before  # no version was touched
    last = read_active_log(run)[-1]
    assert (last["action"], last["from"], last["to"]) == ("promote", 2, 3)
    assert last["evidence"]["validation_chunk"] == 4
    assert check_lineage(run) == []


@pytest.mark.parametrize("evidence, text", [
    ({**GOOD, "passed": False}, "not met"),
    ({"passed": True, "reason": "x"}, "missing"),
    ({**GOOD, "reason": " "}, "reason"),
    ({**GOOD, "validation_chunk": 3}, "overlaps"),  # v3 trained on C1-C3
])
def test_a_failed_promotion_leaves_everything_unchanged(run, evidence, text):
    n_log = len(read_active_log(run))
    with pytest.raises(RegistryError, match=text):
        promote_version(run, 3, evidence)
    assert read_active(run) == 2 and len(read_active_log(run)) == n_log


def test_promotion_edge_cases(run):
    with pytest.raises(RegistryError, match="already active"):
        promote_version(run, 2, GOOD)
    with pytest.raises(RegistryError, match="does not exist"):
        promote_version(run, 9, GOOD)
    assert read_active(run) == 2


def test_a_corrupt_or_missing_artifact_blocks_promotion_and_rollback(run):
    f = version_dir(run, 3) / "syn__x.csv.joblib"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(RegistryError, match="changed"):
        promote_version(run, 3, GOOD)
    g = version_dir(run, 1) / "syn__x.csv.joblib"
    g.unlink()
    with pytest.raises(RegistryError, match="missing"):
        rollback_active(run, 1, "restore the first champion")
    assert read_active(run) == 2


def test_a_legacy_version_without_hashes_is_blocked(run):
    p = version_dir(run, 1) / "meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    del meta["artifacts"]
    p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RegistryError, match="legacy"):
        rollback_active(run, 1, "restore")
    assert read_active(run) == 2


def test_rollback_keeps_the_history_and_every_version(run):
    promote_version(run, 3, GOOD)
    before = _tree(run)
    rollback_active(run, 2, "v3 produced too many alerts in use")
    assert read_active(run) == 2 and _tree(run) == before and list_versions(run) == [1, 2, 3]
    log = read_active_log(run)
    assert [e["action"] for e in log] == ["run_end", "promote", "rollback"]
    assert (log[-1]["from"], log[-1]["to"]) == (3, 2) and "too many" in log[-1]["reason"]
    assert lineage_table(run).set_index("version").loc[3, "state"] == "rolled back"
    rollback_active(run, 3, "re-check")  # v3 was active once, so it is a valid target
    assert read_active(run) == 3


def test_rollback_rules(run):
    with pytest.raises(ValueError, match="reason"):
        rollback_active(run, 1, " ")
    with pytest.raises(RegistryError, match="already active"):
        rollback_active(run, 2, "same")
    with pytest.raises(RegistryError, match="never a champion"):
        rollback_active(run, 3, "not a champion yet")
    with pytest.raises(RegistryError, match="does not exist"):
        rollback_active(run, 9, "none")
    assert read_active(run) == 2


def test_a_broken_parent_chain_and_a_corrupt_log_are_reported(run):
    p = version_dir(run, 2) / "meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["parent_version"] = 5
    p.write_text(json.dumps(meta), encoding="utf-8")
    assert any("v2" in x for x in check_lineage(run))
    (run / "active_log.jsonl").write_text("{broken\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="corrupt"):
        read_active_log(run)