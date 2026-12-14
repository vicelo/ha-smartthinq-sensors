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
