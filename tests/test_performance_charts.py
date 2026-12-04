from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree

import pytest

from simple_ai_trading import storage
from simple_ai_trading.performance_charts import EquityPoint, render_equity_svg, write_equity_svg


def test_render_equity_svg_contains_day_trading_performance_labels() -> None:
    svg = render_equity_svg(
        [
            EquityPoint(0, 1000.0, 0.0, 1704067200000),
            EquityPoint(1, 980.0, 0.02, 1704153600000),
            EquityPoint(2, 1030.0, 0.01, 1704240000000),
        ]
    )

    assert svg.startswith("<svg")
    assert "day-trading simulation timeline" in svg
    assert "2024-01-01" in svg
    assert "years" in svg
    assert "max drawdown" in svg


def test_write_equity_svg_creates_parent_directory(tmp_path) -> None:
    path = write_equity_svg([EquityPoint(0, 1.0, 0.0)], tmp_path / "charts" / "backtest.svg")

    assert path.exists()
    assert "<polyline" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "point",
    [EquityPoint(0, math.nan), EquityPoint(0, 1000.0, math.inf)],
)
def test_write_equity_svg_rejects_nonfinite_points_without_replacing_output(
    tmp_path: Path, point: EquityPoint
) -> None:
    output = tmp_path / "existing.svg"
    output.write_bytes(b"previous completed chart")

    with pytest.raises(ValueError, match="finite"):
        write_equity_svg([point], output)

    assert output.read_bytes() == b"previous completed chart"
    assert list(tmp_path.iterdir()) == [output]


def test_render_equity_svg_scales_extreme_finite_equity() -> None:
    chart = ElementTree.fromstring(
        render_equity_svg([EquityPoint(0, -1.7e308), EquityPoint(1, 1.7e308)])
    )
    lines = chart.findall("{http://www.w3.org/2000/svg}polyline")
    equity = [
        tuple(map(float, coordinate.split(",")))
        for coordinate in lines[1].attrib["points"].split()
    ]

    assert all(math.isfinite(value) for coordinate in equity for value in coordinate)
    assert equity[0][1] > equity[1][1]


def test_write_equity_svg_preserves_previous_output_if_publication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "existing.svg"
    output.write_bytes(b"previous completed chart")

    def fail_replace(_source, _destination):
        raise OSError("fixture replacement failed")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(OSError, match="fixture replacement failed"):
        write_equity_svg([EquityPoint(0, 1000.0)], output)

    assert output.read_bytes() == b"previous completed chart"
    assert list(tmp_path.iterdir()) == [output]
