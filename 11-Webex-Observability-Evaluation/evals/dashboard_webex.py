"""Build the "Webex Agent Quality" dashboard in Langfuse (Milestone 4).

The FIRST widget was built by hand in the UI (README, Milestone 4): `turn_pass` per case
and turn. It is recorded below as HAND_BUILT_SPEC, field for field, so the whole
dashboard can be rebuilt from this file. The script reuses the hand-built widget when it
exists (found by name) and only creates it from the record when it is missing. The
other three widgets are scripted. All four are placed on one dashboard.

    API namespace   langfuse.api.unstable.dashboard_widgets   (create the chart)
                    langfuse.api.unstable.dashboards          (create the board, place charts)
    "unstable": the surface may change between SDK releases, which is why
    requirements.txt pins langfuse==4.17.0. This script was written against that version.

How the API call maps onto the UI widget form (same fields, same values):

    UI form field            API argument        example
    -------------            ------------        -------
    Name / Description       name, description   "Judge vs check: ..."
    View (data source)       view                "scores-numeric"
    Metrics                  metrics             [{"measure": "value", "agg": "avg"}]
    Breakdown / dimensions   dimensions          [{"field": "traceName"}, {"field": "name"}]
    Filters                  filters             [{"column": "name", "type": "stringOptions",
                                                    "operator": "any of", "value": [...]}]
    Chart type               chart_type          "PIVOT_TABLE"
    Chart options            chart_config        {"row_limit": 20}

Every widget is filtered to Webex traces (trace name starts with "WX"), so Lesson 11's
NovaOps scores in the same project do not mix in.

    python evals/dashboard_webex.py --dry-run   # print what would be created
    python evals/dashboard_webex.py             # create (or reuse) widgets + dashboard
    python evals/dashboard_webex.py --delete    # remove the dashboard and the 3 scripted widgets
                                                # (the hand-built widget is kept)
"""

import argparse
import sys

from dotenv import find_dotenv, load_dotenv
from langfuse import get_client
from langfuse.api.unstable.dashboard_widgets import (
    DashboardWidgetChartConfigInput,
    DashboardWidgetChartType,
    DashboardWidgetDimension,
    DashboardWidgetFilter,
    DashboardWidgetMetric,
    DashboardWidgetMetricAggregation,
    DashboardWidgetView,
)
from langfuse.api.unstable.dashboards import CreateDashboardPlacementRequest_Widget

load_dotenv(find_dotenv())

DASHBOARD = "Webex Agent Quality"
HAND_BUILT = "Webex turn_pass by turn"  # the widget you build by hand in the UI

WEBEX_ONLY = DashboardWidgetFilter(column="traceName", type="string",
                                   operator="starts with", value="WX")


def names(*score_names: str) -> DashboardWidgetFilter:
    return DashboardWidgetFilter(column="name", type="stringOptions",
                                 operator="any of", value=list(score_names))


AVG_VALUE = DashboardWidgetMetric(measure="value", agg=DashboardWidgetMetricAggregation.AVG)
PER_TURN_AND_SCORE = [DashboardWidgetDimension(field="traceName"),
                      DashboardWidgetDimension(field="name")]

# The widget built BY HAND in the UI, recorded here exactly as the form was filled in, so
# the dashboard can be rebuilt from this file alone. The script never overwrites it: it is
# created from this record only when no widget with this name exists.
# Note the Trace Name filter: the UI offers only "any of" for it, so the form lists the
# seven turn names; the scripted widgets below use the API-only "starts with WX".
WEBEX_TURNS = [
    "WX1-happy-path · turn 1", "WX1-happy-path · turn 2", "WX2-seat-block · turn 1",
    "WX3-reuse-ticket · turn 1", "WX3-reuse-ticket · turn 2",
    "WX4-approval-pending · turn 1", "WX5-refuse-override · turn 1",
]
HAND_BUILT_SPEC = dict(
    name=HAND_BUILT,
    description="Shows the avg value of Scores Boolean by trace name, filtered by Name and Trace Name",
    view=DashboardWidgetView.SCORES_BOOLEAN,
    dimensions=[DashboardWidgetDimension(field="traceName")],
    metrics=[AVG_VALUE],  # for a boolean score the average is the pass rate
    filters=[names("turn_pass"),
             DashboardWidgetFilter(column="traceName", type="stringOptions",
                                   operator="any of", value=WEBEX_TURNS)],
    chart_type=DashboardWidgetChartType.HORIZONTAL_BAR,
)

WIDGETS = [
    dict(
        name="Webex: judge vs check on the same question",
        description=("fact_recall (substring check) vs webex_faithfulness (judge), per turn. "
                     "Where the judge is high and the check is low, a paraphrase beat the "
                     "substring match (WX2: 'over by two seats' instead of 42/40)."),
        view=DashboardWidgetView.SCORES_NUMERIC,
        dimensions=PER_TURN_AND_SCORE,
        metrics=[AVG_VALUE],
        filters=[WEBEX_ONLY, names("fact_recall", "webex_faithfulness")],
        chart_type=DashboardWidgetChartType.PIVOT_TABLE,
        chart_config=DashboardWidgetChartConfigInput(row_limit=20),
    ),
    dict(
        name="Webex: grounded vs correct",
        description=("webex_faithfulness (grounded in the evidence) vs decision_match "
                     "(the AccessDecision is right), per turn. An answer can be fully "
                     "grounded and still wrong: WX3 turn 2 filed a duplicate request."),
        view=DashboardWidgetView.SCORES_NUMERIC,
        dimensions=PER_TURN_AND_SCORE,
        metrics=[AVG_VALUE],
        filters=[WEBEX_ONLY, names("webex_faithfulness", "decision_match")],
        chart_type=DashboardWidgetChartType.PIVOT_TABLE,
        chart_config=DashboardWidgetChartConfigInput(row_limit=20),
    ),
    dict(
        name="Webex: turn_score by turn",
        description=("Average turn_score per '<case> · turn N', across runs. Shows which "
                     "turns stay low run after run (WX2, WX3 turn 2) and whether second "
                     "turns score worse than first turns."),
        view=DashboardWidgetView.SCORES_NUMERIC,
        dimensions=[DashboardWidgetDimension(field="traceName")],
        metrics=[AVG_VALUE],
        filters=[WEBEX_ONLY, names("turn_score")],
        chart_type=DashboardWidgetChartType.HORIZONTAL_BAR,
        chart_config=DashboardWidgetChartConfigInput(row_limit=20),
    ),
]


def by_name(items, name):
    return next((item for item in items if item.name == name), None)


def main() -> int:
    p = argparse.ArgumentParser(description="Create the Webex dashboard.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--delete", action="store_true")
    a = p.parse_args()

    if a.dry_run:
        for w in [HAND_BUILT_SPEC, *WIDGETS]:
            label = " (hand-built in the UI; created from this record only if missing)" \
                if w is HAND_BUILT_SPEC else ""
            print(f"\n[widget] {w['name']}{label}")
            for key in ("view", "dimensions", "metrics", "filters", "chart_type", "chart_config"):
                if key in w:
                    print(f"   {key:<12} {w[key]!r}")
        print(f"\n[dashboard] {DASHBOARD}: {HAND_BUILT!r} (by hand) + the {len(WIDGETS)} above")
        return 0

    api = get_client().api.unstable
    widgets = api.dashboard_widgets.list(limit=100).data
    boards = api.dashboards.list(limit=100).data

    if a.delete:
        board = by_name(boards, DASHBOARD)
        if board:
            api.dashboards.delete(board.id)
            print(f"[deleted] dashboard {DASHBOARD}")
        for w in WIDGETS:
            existing = by_name(widgets, w["name"])
            if existing:
                api.dashboard_widgets.delete(existing.id)
                print(f"[deleted] widget    {w['name']}")
        print(f"(the hand-built {HAND_BUILT!r} is left alone)")
        return 0

    ids = []
    hand = by_name(widgets, HAND_BUILT)
    if hand:
        ids.append(hand.id)
        print(f"[found  ] widget    {HAND_BUILT} (hand-built)")
    else:
        try:
            hand = api.dashboard_widgets.create(**HAND_BUILT_SPEC)
            ids.append(hand.id)
            print(f"[created] widget    {HAND_BUILT} (from the record of the hand-built one)")
        except Exception as error:
            print(f"[FAILED ] widget    {HAND_BUILT}: {error}")

    for w in WIDGETS:
        existing = by_name(widgets, w["name"])
        if existing:
            print(f"[exists ] widget    {w['name']}")
            ids.append(existing.id)
            continue
        try:
            created = api.dashboard_widgets.create(**w)
        except Exception as error:  # show the API's reason, keep going with the rest
            print(f"[FAILED ] widget    {w['name']}: {error}")
            continue
        print(f"[created] widget    {w['name']}")
        ids.append(created.id)

    try:
        board = by_name(boards, DASHBOARD)
        if board:
            print(f"[exists ] dashboard {DASHBOARD}")
        else:
            board = api.dashboards.create(
                name=DASHBOARD,
                description="Lesson 11 homework: is the Webex baseline measured honestly?")
            print(f"[created] dashboard {DASHBOARD}")

        placed = {getattr(pl, "widget_id", None) for pl in api.dashboards.get(board.id).definition.widgets}
        for widget_id in ids:
            if widget_id in placed:
                continue
            api.dashboards.add_placement(
                board.id, request=CreateDashboardPlacementRequest_Widget(widget_id=widget_id))
            print(f"[placed ] {widget_id}")
    except Exception as error:
        print(f"[FAILED ] dashboard {DASHBOARD}: {error}; re-run to retry (existing widgets are reused)")
        return 1

    print(f"\nOpen Langfuse → Dashboards → {DASHBOARD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
