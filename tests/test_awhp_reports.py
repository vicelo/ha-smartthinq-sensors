"""Timing and telemetry regressions independent of the LG cloud."""

from unittest.mock import patch

import pytest

from custom_components.smartthinq_sensors.wideq.devices.awhp import (
    INLET,
    OUTLET,
    POWER,
    TARGET,
    HeatPumpReports,
)

START = 1_790_000_000_000
CLOCK = "custom_components.smartthinq_sensors.wideq.devices.awhp.time"
HEAT = {
    "online": True,
    "airState.operation": 1,
    "airState.opMode": 4,
    TARGET: 45,
    INLET: 17,
    OUTLET: 17.5,
    POWER: 1500,
}


def feed(reports, minute, *, heat=True, **values):
    stamp = START + minute * 60_000
    report = {**HEAT, "timestamp": stamp, **values}
    with patch(CLOCK, return_value=stamp / 1000):
        if reports.accept(report):
            reports.observe_heat(report, water_heat=heat)
            return True
    return False


def test_cold_flat_circuit_requires_continuous_fresh_reports():
    reports = HeatPumpReports()
    for minute in (0, 5, 10, 15, 19):
        assert feed(reports, minute)
        assert reports.heating == "observing"
    assert feed(reports, 20)
    assert reports.heating == "no_rise"
    assert reports.power == "measured"  # Constant power alone proves nothing.
    assert feed(reports, 25, **{OUTLET: 20})
    assert reports.heating == "rising"
    assert feed(reports, 30, **{OUTLET: 44})
    assert reports.heating == "near_target"


@pytest.mark.parametrize(
    "change",
    [
        {INLET: None},
        {OUTLET: "-"},
        {TARGET: 40},
        {"airState.miscFuncState.hotWater": 1},
        {"airState.2nd.operation": 1},
        {"airState.diagCode": 12},
        {"heat": False},
    ],
)
def test_do_not_bridge_incomplete_or_unrelated_heating_samples(change):
    reports = HeatPumpReports()
    for minute in (0, 5, 10, 15):
        feed(reports, minute)
    feed(reports, 20, **change)
    assert reports.heating != "no_rise"
    feed(reports, 25)
    assert reports.heating == "observing"


def test_elapsed_time_alone_cannot_trigger_no_rise():
    reports = HeatPumpReports()
    feed(reports, 0)
    feed(reports, 25)
    assert reports.heating == "observing"
    assert not feed(reports, 30, timestamp=START)
    assert reports.heating == "unknown"
    for minute in (35, 40, 45, 50, 55):
        feed(reports, minute, **{OUTLET: 22})
    assert reports.heating == "temperature_difference"


def test_older_responses_and_late_matching_values_cannot_confirm():
    reports = HeatPumpReports()
    feed(reports, 0)
    reports.sent(TARGET, 40, START + 1)
    reports.sent(TARGET, 45, START + 2)
    reports.sent(TARGET, 40, START + 1)
    feed(reports, 5, **{TARGET: 40})
    assert reports.commands[TARGET].status == "pending"
    feed(reports, 25, **{TARGET: 45})
    assert reports.commands[TARGET].status == "unconfirmed"
    reports.sent(TARGET, 45, START + 26 * 60_000)
    reports.disconnected()
    feed(reports, 30)
    assert reports.commands[TARGET].status == "unconfirmed"


def test_first_clock_after_an_offline_response_must_advance():
    reports = HeatPumpReports()
    assert not feed(reports, 0, online=False)
    assert not feed(reports, 0)
    assert feed(reports, 5)
    assert reports.kind == "fresh"


def test_unclocked_confirmation_is_not_proof():
    reports = HeatPumpReports()
    reports.sent(TARGET, 45, START)
    assert feed(reports, 5, timestamp=None)
    assert reports.commands[TARGET].status == "pending"
    assert reports.kind == "unclocked"
    assert feed(reports, 25, timestamp=None)
    assert reports.commands[TARGET].status == "unconfirmed"


@pytest.mark.parametrize(
    "change",
    [
        {"online": None},
        {"airState.2nd.operation": 1},
        {"airState.miscFuncState.hotWater": 1},
        {"airState.diagCode": 1},
    ],
)
def test_standby_exception_requires_positive_evidence(change):
    reports = HeatPumpReports()
    idle = {"airState.operation": 0, **change}
    assert feed(reports, 0, **idle)
    assert not feed(reports, 0, **idle)
    assert reports.kind == "replayed"


def test_repeated_requests_cannot_mask_a_flat_circuit():
    reports = HeatPumpReports()
    for minute in (0, 5, 10, 15, 20):
        reports.sent(TARGET, 45, START + minute * 60000 - 100)
        feed(reports, minute)
    assert reports.heating == "no_rise"


OP = "airState.operation"
SECOND = "airState.2nd.operation"
DUAL = {
    SECOND: 1,
    "airState.diagCode": 0,
    "airState.miscFuncState.hotWater": 0,
    "airState.miscFuncState.awhpTempSwitch": 1,
}


@pytest.mark.parametrize(
    ("command", "change", "confirmed"),
    [
        (257, {}, True),
        (257, {OP: "1", SECOND: "1"}, True),
        (257, {OP: 257}, True),
        (257, {OP: 257, SECOND: 0}, False),
        (257, {OP: 256}, False),
        (257, {OP: 0}, False),
        (257, {SECOND: 0}, False),
        (257, {SECOND: True}, False),
        (257, {OP: True}, False),
        (257, {SECOND: None}, False),
        (257, {"airState.diagCode": 4}, False),
        (257, {"online": None}, False),
        (257, {"online": False}, False),
        (0, {OP: 0}, False),
        (0, {OP: 0, SECOND: 0}, True),
    ],
)
def test_split_operation_matches_only_consistent_feedback(command, change, confirmed):
    r = HeatPumpReports(split_operation=True)
    r.sent(OP, command, START)
    feed(r, 1, **{**DUAL, **change})
    assert (r.commands[OP].status == "confirmed") is confirmed


def test_replayed_or_expired_split_feedback_cannot_confirm():
    r = HeatPumpReports(split_operation=True)
    feed(r, 0, **DUAL)
    r.sent(OP, 257, START)
    assert not feed(r, 5, timestamp=START, **DUAL)
    assert r.commands[OP].status == "pending"
    feed(r, 21, **DUAL)
    assert r.commands[OP].status == "unconfirmed"


def test_split_model_matching_is_opt_in():
    r = HeatPumpReports()
    r.sent(OP, 257, START)
    feed(r, 1, **DUAL)
    assert r.commands[OP].status == "pending"
    assert r.heating == "unknown"


@pytest.mark.parametrize(
    "change",
    [
        {OP: 0},
        {SECOND: None},
        {"airState.miscFuncState.hotWater": 1},
        {"airState.miscFuncState.awhpTempSwitch": 0},
        {"airState.diagCode": 3},
        {"online": None},
        {INLET: None},
        {TARGET: None},
    ],
)
def test_incomplete_dual_heat_cannot_trigger_flat_alert(change):
    r = HeatPumpReports(split_operation=True)
    for m in (0, 5, 10, 15):
        feed(r, m, **DUAL)
    feed(r, 20, **{**DUAL, **change})
    assert r.heating == "unknown"
    feed(r, 25, **DUAL)
    assert r.heating == "observing"


def test_split_water_observation_restarts_when_circuit_changes():
    r = HeatPumpReports(split_operation=True)
    for m in (0, 5, 10, 15, 20):
        feed(r, m, **DUAL)
    assert r.heating == "no_rise"
    feed(r, 25, **{**DUAL, SECOND: 0})
    assert r.heating == "observing"
    feed(r, 30, **{**DUAL, OUTLET: 25})
    assert r.heating == "observing"
    feed(r, 35, **{**DUAL, OUTLET: 29})
    assert r.heating == "rising"
    feed(r, 40, **{**DUAL, OUTLET: 44})
    assert r.heating == "near_target"


def test_split_missing_second_requires_self_contained_native_ack():
    reports = HeatPumpReports(split_operation=True)
    reports.sent(OP, 257, START)
    assert feed(reports, 1, **{"airState.diagCode": 0})
    assert reports.commands[OP].status == "pending"
    assert feed(reports, 2, **{OP: 257, "airState.diagCode": 0})
    assert reports.commands[OP].status == "confirmed"
    assert reports.heating == "unknown"
    reports.sent(OP, 0, START + 121000)
    assert feed(reports, 3, **{OP: 0, "airState.diagCode": 0})
    assert reports.commands[OP].status == "pending"
