from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments.run_all import CHOSEN, run_grid, save_results

MARKER = Path("experiments/FINAL_TEST_DONE")


def check_guards(final: bool, chosen: Path = CHOSEN, marker: Path = MARKER) -> None:
    if not final:
        raise SystemExit("Refusing: pass --final to run the test set (single run).")
    if not chosen.exists():
        raise SystemExit("Refusing: chosen_config.yaml missing (tune on validation first).")
    if marker.exists():
        raise SystemExit("Refusing: final test already done (FINAL_TEST_DONE exists).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    check_guards(args.final)

    per, pooled = run_grid("test", final=True)
    d = save_results(per, pooled, "TEST")
    MARKER.write_text(f"final test run, results in {d}\n", encoding="utf-8")

    cols = ["model", "n_windows", "n_detected", "n_alerts", "precision", "recall", "f1",
            "false_alarms_per_day", "delay_minutes"]
    print(pooled[cols].to_string(index=False))
    print(f"\nSaved to {d}")


if __name__ == "__main__":
    main()