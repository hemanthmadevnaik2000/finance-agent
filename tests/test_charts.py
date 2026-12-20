import struct

import matplotlib.image as mpimg
import pytest

from finance_agent import charts
from finance_agent.contracts import GroupValue, IncomeExpenseRow, MonthValue
from finance_agent.errors import ChartRenderError

MONTHS = ["2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]


def size(path):
    b = path.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", b[16:24])


def not_blank(path):
    img = mpimg.imread(path)
    assert tuple(img[0, 0][:3]) == (1.0, 1.0, 1.0)  # surface-coloured corner
    assert (img[..., :3] < 0.95).any()  # something was drawn


def leftovers(tmp_path):
    return [p.name for p in tmp_path.iterdir() if p.suffix != ".png"]


def test_trend(tmp_path):
    pts = [MonthValue(m, v) for m, v in zip(MONTHS, [900, 1200, 800, 1500, 1100, 2000])]
    roll = [None, None, 966.67, 1166.67, 1133.33, 1533.33]
    p = tmp_path / "t.png"
    charts.render_trend(p, pts, roll, title="Monthly spending", subtitle="Jul–Dec 2025")
    assert size(p) == (1200, 675)
    not_blank(p)
    assert leftovers(tmp_path) == []


def test_trend_edge_cases(tmp_path):
    p = tmp_path / "one.png"
    charts.render_trend(p, [MonthValue("2025-12", 500)], [None], title="t", subtitle="s", partial_last=True)
    not_blank(p)
    q = tmp_path / "close.png"  # end labels that would collide are separated, not stacked
    charts.render_trend(q, [MonthValue(m, 1000) for m in MONTHS], [None, None, 1000, 1000, 1000, 1000],
                        title="t", subtitle="s")
    not_blank(q)


def test_donut_with_other(tmp_path):
    items = [GroupValue(k, v, 1) for k, v in [("HOUSING", 1850), ("FOOD", 640), ("TRAVEL", 300), ("Other", 120)]]
    p = tmp_path / "d.png"
    charts.render_donut(p, items, 2910, title="Spending by category", subtitle="November 2025")
    assert size(p) == (1200, 675)
    not_blank(p)


def test_donut_single_and_max_slots(tmp_path):
    charts.render_donut(tmp_path / "one.png", [GroupValue("FOOD", 100, 1)], 100, title="t", subtitle="s")
    eight = [GroupValue(f"CAT{i}", 100 - i, 1) for i in range(8)]
    charts.render_donut(tmp_path / "eight.png", eight, 800, title="t", subtitle="s")
    nine = [GroupValue(f"CAT{i}", 100 - i, 1) for i in range(9)]
    with pytest.raises(ChartRenderError):
        charts.render_donut(tmp_path / "nine.png", nine, 900, title="t", subtitle="s")
    assert not (tmp_path / "nine.png").exists()


@pytest.mark.parametrize("show_net", [True, False])
def test_income_expense_with_deficits(tmp_path, show_net):
    rows = [IncomeExpenseRow(m, i, e, i - e) for m, i, e in zip(MONTHS, [5000, 5000, 0, 5200, 5000, 0], [4200, 5600, 3000, 4100, 6100, 2500])]
    p = tmp_path / f"i{show_net}.png"
    charts.render_income_expense(p, rows, show_net=show_net, title="Income vs expenses", subtitle="Jul–Dec 2025")
    assert size(p) == (1200, 675)
    not_blank(p)


def test_top_bars_height_follows_row_count(tmp_path):
    two = [GroupValue("GROCERIES", 320, 2), GroupValue("RESTAURANT", 50, 1)]
    ten = [GroupValue(f"SUB{i}", 500 - 40 * i, 1) for i in range(10)]
    charts.render_top_bars(tmp_path / "2.png", two, title="Food spending by type", subtitle="Sep–Nov 2025")
    charts.render_top_bars(tmp_path / "10.png", ten, title="t", subtitle="s")
    assert size(tmp_path / "2.png")[1] < size(tmp_path / "10.png")[1]
    not_blank(tmp_path / "2.png")


def test_formatting_helpers():
    assert charts.money(1850) == "$1,850" and charts.money(-120.4) == "-$120" and charts.money(0) == "$0"
    assert charts.pretty_name("FAST_FOOD") == "Fast food" and charts.pretty_name("Other") == "Other"
    assert charts._month_labels(["2025-12", "2026-01", "2026-02"]) == ["Dec\n2025", "Jan\n2026", "Feb"]
    assert charts._month_labels(["2025-11", "2025-12"], partial_last=True) == ["Nov\n2025", "Dec*"]


def test_palette_matches_validated_slots():
    assert charts.SERIES[0] == "#257de0" and charts.GREEN == "#008a17" and charts.RED == "#ec4647"
    assert len(set(charts.SERIES)) == 8
