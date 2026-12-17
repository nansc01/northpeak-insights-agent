import pytest

from insights_agent.agent import OfflineAgent
from insights_agent.tools import SqlNotAllowed, check_sql, make_tools


@pytest.mark.parametrize("bad", [
    "drop table campaign_daily",
    "select 1; delete from campaign_daily",
    "update campaign_daily set spend = 0",
    "with x as (select 1) insert into campaign_daily select * from x",
    "attach 'other.db'",
])
def test_sql_guard_blocks_writes(bad):
    with pytest.raises(SqlNotAllowed):
        check_sql(bad)


def test_sql_guard_allows_select():
    assert check_sql("select channel, sum(spend) from campaign_daily group by 1;") .startswith("select")


def test_run_sql_returns_rows_and_caps(index, settings):
    _, run_sql, _ = make_tools(index, settings)
    out = run_sql("select * from campaign_daily")
    assert out["columns"][:2] == ["date", "channel"]
    assert len(out["rows"]) == 50


def test_kpi_tool(index, settings):
    _, _, kpi = make_tools(index, settings)
    assert "revenue / spend" in kpi("ROAS")


def test_agent_routes_numbers_to_sql_and_flags_incident(index, settings):
    r = OfflineAgent(index, settings).ask("What was Meta CPA in October?")
    tools = [c["tool"] for c in r.tool_calls]
    assert tools == ["run_sql", "search_docs"]
    assert "channel = 'Meta'" in r.tool_calls[0]["args"]["query"]
    assert "inflated" in r.text


def test_agent_routes_definitions(index, settings):
    r = OfflineAgent(index, settings).ask("How is ROAS defined?")
    assert r.tool_calls[0]["tool"] == "get_kpi_definition"


def test_agent_routes_questions_to_rag(index, settings):
    r = OfflineAgent(index, settings).ask("How should we judge CTV performance?")
    assert r.tool_calls[0]["tool"] == "search_docs"
    assert "Sources:" in r.text


def test_tool_type_hints_are_real_types(index, settings):
    """Gemini's SDK checks arguments with isinstance(); string hints break it on Python 3.9."""
    import inspect
    for tool in make_tools(index, settings):
        for p in inspect.signature(tool).parameters.values():
            assert isinstance(p.annotation, type), f"{tool.__name__}.{p.name} hint is {p.annotation!r}"
