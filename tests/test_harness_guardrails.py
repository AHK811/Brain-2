from __future__ import annotations

import pytest

from bench.harness.run_all import main


def test_the_harness_refuses_to_report_an_empty_selection() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--ops", "rmsnorm softmax attention", "--dtypes", "fp32"])
    assert "no workloads" in str(caught.value), (
        "an unsplit multi-op string must fail loudly instead of writing a zero-row pass"
    )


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
