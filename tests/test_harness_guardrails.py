from __future__ import annotations

import pytest

from bench.harness.run_all import main


def test_the_harness_refuses_to_report_an_empty_selection() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--ops", "rmsnorm softmax attention", "--dtypes", "fp32"])
    assert "no workloads" in str(caught.value), (
        "an unsplit multi-op string must fail loudly instead of writing a zero-row pass"
    )


def test_parity_verdict_reports_coverage_and_refuses_to_claim_full_parity(capsys) -> None:
    from bench.harness.run_all import REQUIRED_OPS, parity_verdict

    def row(op: str, key: str, **extra) -> dict:
        base = {"key": key, "op": op, "backend": "rust_cpu", "status": "ok", "parity_pass": True,
                "max_abs_err": 1e-6, "rel_l2_err": 1e-7, "worst_element_over_budget": -1.0}
        base.update(extra)
        return base

    rows = [row(op, f"{op}_fp32_x") for op in REQUIRED_OPS]
    pairs = {(r["key"], r["backend"]) for r in rows}
    verdict = parity_verdict(rows, set(REQUIRED_OPS), expected_pairs=pairs, full_scope=True)
    assert verdict["full_parity"] and verdict["complete"] and verdict["scope"] == "full"
    assert verdict["max_abs_err"] == pytest.approx(1e-6)

    assert not parity_verdict(rows, set(REQUIRED_OPS), ["pytorch_eager"], expected_pairs=pairs, full_scope=True)["full_parity"], (
        "an excluded backend is partial parity, never full parity"
    )
    dropped = [item for item in rows if item["op"] != "forward"]
    partial = parity_verdict(dropped, set(REQUIRED_OPS))
    assert partial["ops_missing"] == ["forward"] and not partial["complete"]
    subset = parity_verdict([rows[0]], {"rmsnorm"})
    assert subset["scope"] == "subset" and subset["complete"]
    empty = parity_verdict([], set(REQUIRED_OPS))
    assert not empty["complete"] and not empty["full_parity"], "a zero-row run is never a pass"


def test_the_harness_prints_spread_without_inventing_rounds(capsys) -> None:
    from bench.harness.run_all import report_row

    report_row({"parity_pass": True, "ms_median": 1.0, "gb_s": 2.0, "rel_l2_err": 0.0, "ms_mad_pct": 12.5})
    unknown = capsys.readouterr().out
    assert "MAD=12.5%" in unknown and "rounds=" not in unknown, (
        "a row without a measured round count must not print one"
    )
    report_row({"parity_pass": True, "ms_median": 1.0, "gb_s": 2.0, "rel_l2_err": 0.0,
                "ms_mad_pct": 12.5, "rounds": 3})
    known = capsys.readouterr().out
    assert "rounds=3 MAD=12.5%" in known


@pytest.mark.parametrize("bad", [
    {"status": "ok", "parity_pass": False},
    {"status": "error", "parity_pass": False},
    {"status": "unavailable", "parity_pass": False},
])
def test_full_parity_fails_closed_on_bad_backend(bad: dict) -> None:
    from bench.harness.run_all import REQUIRED_OPS, parity_verdict

    rows = [{"key": op, "op": op, "backend": "reference", "status": "ok", "parity_pass": True}
            for op in REQUIRED_OPS]
    pairs = {(r["key"], r["backend"]) for r in rows}
    rows.append({"key": "forward", "op": "forward", "backend": "other", **bad})
    pairs.add(("forward", "other"))
    assert not parity_verdict(rows, set(REQUIRED_OPS), expected_pairs=pairs, full_scope=True)["full_parity"]


def test_full_parity_requires_every_pair_and_full_scope() -> None:
    from bench.harness.run_all import REQUIRED_OPS, parity_verdict

    rows = [{"key": op, "op": op, "backend": "reference", "status": "ok", "parity_pass": True}
            for op in REQUIRED_OPS]
    pairs = {(r["key"], r["backend"]) for r in rows}
    assert not parity_verdict(rows, set(REQUIRED_OPS), expected_pairs=pairs | {("forward", "other")},
                              full_scope=True)["full_parity"]
    assert not parity_verdict(rows, set(REQUIRED_OPS), expected_pairs=pairs)["full_parity"]
