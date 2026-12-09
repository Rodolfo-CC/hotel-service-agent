"""Deterministic evaluation runner for the Hotel Service Multi-Agent Assistant.

Runs the 20 frozen synthetic cases from ``evaluation/test_cases.json`` against
the SAME deterministic entry points the app uses:

- order cases   -> ``services.order_service`` (pure Python, no agents/MCP)
- menu cases    -> ``services.order_service.list_available_menu_items``
- rag cases     -> ``rag.retrieve.retrieve_hotel_context`` (Member A's entry)
- routing cases -> ``app.route_intent`` (Member B's deterministic router)

LLM-driven phrasing is never compared literally. Each case checks the routing
decision, the contract fields, key facts, error codes, and side effects.

Baseline strategy: ``data/orders.json`` is the only runtime-mutable state, so
it is reset to the empty baseline before every order case and restored after
the run (see ``data/menu.json`` comment: menu is the static restorable
baseline). Run from the repo root::

    python -m evaluation.run_tests            # human-readable summary
    python -m evaluation.run_tests --json     # also writes evaluation/report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # allow running as a plain script too

TEST_CASES_PATH = REPO_ROOT / "evaluation" / "test_cases.json"
REPORT_PATH = REPO_ROOT / "evaluation" / "report.json"

from services import order_service  # noqa: E402  (deterministic, always available)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_test_cases(path: Path = TEST_CASES_PATH) -> list[dict[str, Any]]:
    """Load the frozen synthetic cases. The file is never modified."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise RuntimeError(f"{path.name} must contain a non-empty 'cases' list.")
    return cases


# ---------------------------------------------------------------------------
# Small assertion helpers
# ---------------------------------------------------------------------------

def _fail(reasons: list[str], message: str) -> None:
    reasons.append(message)


def _check_rag_case(case: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    """Query Member A's deterministic retrieval entry point."""
    from rag.retrieve import retrieve_hotel_context

    query = case["input"]["query"]
    expect = case["expect"]
    result = retrieve_hotel_context(query)
    passages = result.get("passages", [])
    joined = " ".join(p.get("text", "") for p in passages).lower()

    if expect.get("status") == "empty":
        # Unsupported fact: explicit empty result, never an invented answer.
        if result.get("status") != "empty" or passages:
            _fail(reasons, f"expected empty retrieval, got {result.get('status')!r}")
    else:
        if result.get("status") != "ok":
            _fail(reasons, f"expected status 'ok', got {result.get('status')!r}")
        for fact in expect.get("must_include", []):
            if fact.lower() not in joined:
                _fail(reasons, f"key fact {fact!r} missing from retrieved passages")
        expected_source = expect.get("source")
        if expected_source and expected_source not in {p.get("source") for p in passages}:
            _fail(reasons, f"expected source {expected_source!r} not among passages")

    return {"actual_status": result.get("status"), "sources": [p.get("source") for p in passages]}


def _check_route_case(case: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    """Call Member B's deterministic router — the same entry point app.py uses."""
    message = case["input"]["message"]
    expected_route = case["expect"]["route"]

    try:
        from app import route_intent  # imports gradio/dotenv; skipped if missing
    except ImportError as exc:
        raise SkipCase(f"app.py dependencies unavailable: {exc}") from exc

    actual_route = route_intent(message)
    if actual_route != expected_route:
        _fail(reasons, f"expected route {expected_route!r}, got {actual_route!r}")
    return {"actual_route": actual_route}


def _check_menu_case(case: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    result = order_service.list_available_menu_items()
    expect = case["expect"]

    if result.get("status") != "ok":
        _fail(reasons, f"expected status 'ok', got {result!r}")
        return {"actual_status": result.get("status")}

    items = result.get("items", [])
    if "min_items" in expect and len(items) < expect["min_items"]:
        _fail(reasons, f"expected >= {expect['min_items']} items, got {len(items)}")
    if "min_available" in expect:
        available = sum(1 for item in items if item.get("available"))
        if available < expect["min_available"]:
            _fail(reasons, f"expected >= {expect['min_available']} available, got {available}")
    for item_id, flag in expect.get("item_availability", {}).items():
        match = next((i for i in items if i.get("item_id") == item_id), None)
        if match is None:
            _fail(reasons, f"item {item_id!r} missing from menu listing")
        elif bool(match.get("available")) != bool(flag):
            _fail(reasons, f"item {item_id!r} availability expected {flag}, got {match.get('available')}")

    return {"items": len(items)}


def _check_order_case(case: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    """Reset the baseline, place the order, assert contract fields AND side effects."""
    payload = case["input"]
    expect = case["expect"]
    item_id = payload["item_id"]

    # Every order case starts from the identical empty baseline (isolation).
    order_service.reset_orders()
    stock_before = order_service.get_current_stock(item_id)
    orders_before = len(order_service.load_orders().get("orders", []))

    result = order_service.place_simulated_order(
        payload["room_number"], item_id, payload["quantity"]
    )

    stock_after = order_service.get_current_stock(item_id)
    orders_after = len(order_service.load_orders().get("orders", []))
    orders_added = orders_after - orders_before
    stock_delta = stock_after - stock_before

    expected_status = expect["status"]
    if result.get("status") != expected_status:
        _fail(reasons, f"expected status {expected_status!r}, got {result.get('status')!r}")

    if expected_status == "SIMULATED":
        if "total" in expect and abs(float(result.get("total", -1)) - float(expect["total"])) > 1e-9:
            _fail(reasons, f"expected total {expect['total']}, got {result.get('total')}")
        pattern = expect.get("order_id_pattern")
        if pattern and not re.match(pattern, str(result.get("order_id", ""))):
            _fail(reasons, f"order_id {result.get('order_id')!r} does not match {pattern!r}")
    else:  # error case: exact agreed error code required
        if result.get("code") != expect.get("code"):
            _fail(reasons, f"expected code {expect.get('code')!r}, got {result.get('code')!r}")

    # Side effects: successful orders persist exactly one record and reduce
    # derived stock; rejected orders leave orders.json and stock untouched.
    if orders_added != expect.get("orders_added"):
        _fail(reasons, f"expected orders_added {expect.get('orders_added')}, got {orders_added}")
    if stock_delta != expect.get("stock_delta"):
        _fail(reasons, f"expected stock_delta {expect.get('stock_delta')}, got {stock_delta}")

    return {
        "actual_status": result.get("status"),
        "code": result.get("code"),
        "total": result.get("total"),
        "order_id": result.get("order_id"),
        "orders_added": orders_added,
        "stock_delta": stock_delta,
    }


class SkipCase(Exception):
    """Raised when a case cannot run because an optional dependency is missing."""


CHECKERS: dict[str, Callable[[dict[str, Any], list[str]], dict[str, Any]]] = {
    "rag_query": _check_rag_case,
    "route_message": _check_route_case,
    "menu_list": _check_menu_case,
    "place_order": _check_order_case,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run one frozen case and return a per-case result record."""
    kind = case["input"]["kind"]
    checker = CHECKERS.get(kind)
    record: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "lead": case.get("lead"),
        "description": case.get("description", ""),
    }
    if checker is None:
        record.update(result="SKIP", detail=f"no checker for input kind {kind!r}")
        return record

    reasons: list[str] = []
    try:
        actual = checker(case, reasons)
    except SkipCase as exc:
        record.update(result="SKIP", detail=str(exc))
        return record
    except Exception as exc:  # a crash is a failure, with the traceback reason
        record.update(result="FAIL", reasons=[f"unexpected {type(exc).__name__}: {exc}"])
        return record

    record["actual"] = actual
    if reasons:
        record.update(result="FAIL", reasons=reasons)
    else:
        record.update(result="PASS")
    return record


def run_all_tests(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Run every case, restore the baseline afterwards, and build the report."""
    results = [run_case(case) for case in cases]
    order_service.reset_orders()  # leave the repo on the clean baseline

    passed = sum(1 for r in results if r["result"] == "PASS")
    failed = sum(1 for r in results if r["result"] == "FAIL")
    skipped = sum(1 for r in results if r["result"] == "SKIP")
    runnable = passed + failed

    by_category: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = by_category.setdefault(r["category"], {"PASS": 0, "FAIL": 0, "SKIP": 0})
        bucket[r["result"]] += 1

    return {
        "suite": "Hotel Service Multi-Agent Assistant - fixed synthetic evaluation",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "success_rate": round(passed / runnable, 4) if runnable else None,
        "by_category": by_category,
        "results": results,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("=" * 72)
    print("Hotel Service Multi-Agent Assistant - evaluation run")
    print("=" * 72)
    for r in report["results"]:
        line = f"[{r['result']:>4}] {r['id']:<8} ({r['category']}, lead {r['lead']})"
        print(line)
        for reason in r.get("reasons", []):
            print(f"       - {reason}")
        if r["result"] == "SKIP":
            print(f"       - skipped: {r.get('detail')}")
    print("-" * 72)
    for category, counts in sorted(report["by_category"].items()):
        print(
            f"{category:<24} PASS {counts['PASS']:>2}  "
            f"FAIL {counts['FAIL']:>2}  SKIP {counts['SKIP']:>2}"
        )
    print("-" * 72)
    rate = report["success_rate"]
    rate_text = f"{rate * 100:.1f}%" if rate is not None else "n/a"
    print(
        f"TOTAL {report['total']}  PASS {report['passed']}  "
        f"FAIL {report['failed']}  SKIP {report['skipped']}  "
        f"success rate (excl. skips): {rate_text}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the fixed synthetic evaluation cases.")
    parser.add_argument("--json", action="store_true", help="write evaluation/report.json")
    args = parser.parse_args()

    cases = load_test_cases()
    report = run_all_tests(cases)
    _print_report(report)

    if args.json:
        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nReport written to {REPORT_PATH.relative_to(REPO_ROOT)}")

    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
