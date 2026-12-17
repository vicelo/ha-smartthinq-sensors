"""Home Assistant availability and command handling for ThinQ heat pumps."""

from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from homeassistant.const import CONF_REGION, CONF_TOKEN

from custom_components.smartthinq_sensors import MAX_DISC_COUNT
from custom_components.smartthinq_sensors.const import (
    CONF_LANGUAGE,
    CONF_USE_API_V2,
    DOMAIN,
    LGE_DEVICES,
)
from custom_components.smartthinq_sensors.wideq import DeviceType
from custom_components.smartthinq_sensors.wideq.core_exceptions import (
    UseOfficialAPIError,
)
from custom_components.smartthinq_sensors.wideq.device_info import DeviceInfo
from custom_components.smartthinq_sensors.wideq.devices.ac import ACMode, ACOp

POWER = "airState.operation"
OP_MODE = "airState.opMode"
SOURCE = "airState.miscFuncState.awhpTempSwitch"
TARGET = "airState.tempState.target"
OUTLET = "airState.tempState.outWaterCurrent"
STAMP = int(time() * 1000) - 60_000  # A recent, advancing test clock.
HEATING = {
    POWER: 1,
    OP_MODE: 4,
    SOURCE: 1,
    TARGET: 42,
    OUTLET: 19,
    "airState.tempState.current": 10,
}


def pump_client(model_type, initial, model_name=None):
    """Fake ThinQ only at the network boundary."""

    def enum(values):
        return {"data_type": "enum", "value_mapping": values}

    model = {
        "Info": {"modelType": model_type},
        "ControlDevice": {},
        "Value": {
            POWER: enum({"0": ACOp.OFF.value, "1": ACOp.RIGHT_ON.value}),
            OP_MODE: enum({"4": ACMode.HEAT.value}),
            "support.airState.opMode": enum({"5": ACMode.HEAT.value}),
            SOURCE: enum({"0": "@AIR", "1": "@WATER"}),
        },
    }
    if model_name:
        model["Value"][POWER]["value_mapping"].update(
            {
                "256": ACOp.LEFT_ON.value,
                "257": ACOp.ALL_ON.value,
            }
        )
    read = AsyncMock(return_value={"snapshot": initial})
    write = AsyncMock(return_value={})
    device = DeviceInfo(
        {
            "deviceId": "test-pump",
            "deviceType": 401,
            "platformType": "thinq2",
            "modelName": model_name or "test",
        }
    )
    return SimpleNamespace(
        emulation=False,
        has_devices=True,
        devices=[device],
        close=AsyncMock(),
        refresh_auth=AsyncMock(),
        model_url_info=AsyncMock(side_effect=[model, {}, {}]),
        local_lang_pack=AsyncMock(return_value={}),
        session=SimpleNamespace(get_device_v2_settings=read, device_v2_controls=write),
    )


def pump_entry(hass):
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_REGION: "FR",
            CONF_LANGUAGE: "fr-FR",
            CONF_TOKEN: "test-token",
            CONF_USE_API_V2: True,
        },
    )
    entry.add_to_hass(hass)
    return entry


@pytest.fixture
async def pump(hass, request):
    """Run the integration with the ThinQ session replaced at the network boundary."""

    client = pump_client(*getattr(request, "param", ("AWHP", HEATING)))
    read = client.session.get_device_v2_settings
    write = client.session.device_v2_controls
    entry = pump_entry(hass)
    with patch(
        "custom_components.smartthinq_sensors.LGEAuthentication.create_client_from_token",
        return_value=client,
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        try:
            await hass.async_block_till_done()
            [entity] = hass.states.async_all("climate")
            coordinator = hass.data[DOMAIN][LGE_DEVICES][DeviceType.AC][0].coordinator
            write.reset_mock()  # Ignore the initial monitoring request.
            yield entity.entity_id, coordinator, read, write
        finally:
            await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("failure", [TimeoutError, None], ids=["timeout", "empty"])
async def test_missing_polls_do_not_turn_heat_off(hass, pump, failure):
    entity_id, coordinator, read, _ = pump
    assert hass.states.get(entity_id).state == "heat"
    read.side_effect = failure
    read.return_value = {"snapshot": {}}
    for _ in range(MAX_DISC_COUNT - 1):
        await coordinator.async_refresh()
        assert hass.states.get(entity_id).state == "heat"
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.side_effect = None
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.return_value = {"snapshot": {**HEATING, POWER: 0}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "off"


@pytest.mark.parametrize("pump", [("AWHP", {})], indirect=True)
async def test_missing_initial_report_recovers_on_first_read(hass, pump):
    entity_id, coordinator, read, _ = pump
    assert hass.states.get(entity_id).state == "unavailable"
    read.return_value = {"snapshot": HEATING}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "heat"


@pytest.mark.parametrize("power", [0, 1], ids=["idle", "heating"])
async def test_frozen_snapshot_requires_a_newer_report(hass, pump, power):
    entity_id, coordinator, read, _ = pump
    report = {**HEATING, POWER: power, "timestamp": float(STAMP)}
    read.return_value = {"snapshot": report}
    await coordinator.async_refresh()
    expected = "heat" if power else "off"
    assert hass.states.get(entity_id).state == expected

    for _ in range(MAX_DISC_COUNT - 1):
        await coordinator.async_refresh()
        assert hass.states.get(entity_id).state == expected
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"

    for stamp in (STAMP, STAMP - 1, None, "invalid", float("inf"), 9_999_999_999_999):
        read.return_value = {"snapshot": {**report, "timestamp": stamp}}
        await coordinator.async_refresh()
        assert coordinator.last_update_success
        assert hass.states.get(entity_id).state == "unavailable"

    # Unchanged temperatures and power are fine when the clock advances.
    for offset in range(1, MAX_DISC_COUNT + 2):
        read.return_value = {"snapshot": {**report, "timestamp": str(STAMP + offset)}}
        await coordinator.async_refresh()
        assert hass.states.get(entity_id).state == expected


@pytest.mark.parametrize(
    "pump", [("SAC_AWHP", {**HEATING, "timestamp": STAMP})], indirect=True
)
async def test_replayed_snapshot_cannot_undo_disconnect(hass, pump):
    entity_id, coordinator, read, _ = pump
    old_report = {**HEATING, POWER: 0, TARGET: 28, "timestamp": STAMP - 1}
    read.return_value = {"snapshot": old_report}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "heat"
    assert hass.states.get(entity_id).attributes["temperature"] == HEATING[TARGET]
    # A replay and three timeouts share the same disconnect threshold.
    read.side_effect = TimeoutError
    for _ in range(MAX_DISC_COUNT - 1):
        await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.side_effect = None
    read.return_value = {"snapshot": {**HEATING, "timestamp": STAMP}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.return_value = {"snapshot": {**HEATING, POWER: 0, "timestamp": STAMP + 1}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "off"


@pytest.mark.parametrize(
    "pump",
    [
        ("AWHP", HEATING),
        ("AWHP", {**HEATING, "timestamp": 0}),
        ("RAC", {**HEATING, "timestamp": STAMP}),
    ],
    indirect=True,
    ids=["no-clock", "invalid-clock", "air-to-air"],
)
async def test_snapshots_without_awhp_clock_keep_polling(hass, pump):
    entity_id, coordinator, _, _ = pump
    for _ in range(MAX_DISC_COUNT + 1):
        await coordinator.async_refresh()
        assert hass.states.get(entity_id).state == "heat"


@pytest.mark.parametrize("field", [POWER, OP_MODE])
@pytest.mark.parametrize("value", [None, "invalid"])
async def test_incomplete_report_is_not_an_off_signal(hass, pump, field, value):
    entity_id, coordinator, read, _ = pump
    report = HEATING.copy()
    if value is None:
        del report[field]
    else:
        report[field] = value
    read.return_value = {"snapshot": report}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.return_value = {"snapshot": HEATING}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "heat"


async def test_missing_outlet_temperature_does_not_report_air(hass, pump):
    entity_id, coordinator, read, _ = pump
    assert hass.states.get(entity_id).attributes["current_temperature"] == 19
    report = HEATING.copy()
    del report[OUTLET]
    read.return_value = {"snapshot": report}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).attributes.get("current_temperature") is None
    read.return_value = {"snapshot": {**HEATING, OUTLET: "-", TARGET: "invalid"}}
    await coordinator.async_refresh()
    assert coordinator.last_update_success
    assert hass.states.get(entity_id).attributes.get("temperature") is None
    read.return_value = {"snapshot": {**HEATING, SOURCE: 0}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).attributes["current_temperature"] == 10


@pytest.mark.parametrize("failure", [TimeoutError(), UseOfficialAPIError(code=9012)])
async def test_failed_command_is_not_replayed_or_assumed(hass, pump, failure):
    entity_id, coordinator, read, write = pump
    write.side_effect = failure
    with pytest.raises(type(failure)):
        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": entity_id, "temperature": 45},
            blocking=True,
        )
    write.assert_awaited_once_with(
        "test-pump", "basicCtrl", "Set", TARGET, 45, ctrl_path=None
    )
    assert hass.states.get(entity_id).attributes["temperature"] == 42
    write.side_effect = None
    read.return_value = {"snapshot": {**HEATING, TARGET: 45}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).attributes["temperature"] == 45


WATTS = "airState.energy.onCurrent"
INLET = "airState.tempState.inWaterCurrent"
IDLE = {**HEATING, POWER: 0, "online": True, WATTS: 0, INLET: 17, "timestamp": STAMP}


@pytest.mark.parametrize("pump", [("AWHP", IDLE)], indirect=True)
async def test_cached_online_standby_is_not_a_disconnect(hass, pump):
    entity_id, coordinator, read, write = pump
    watts = next(
        s
        for s in hass.states.async_all("sensor")
        if s.attributes.get("unit_of_measurement") == "W"
    )
    inlet = next(
        s for s in hass.states.async_all("sensor") if s.state in ("17", "17.0")
    )
    assert float(watts.state) == 0
    for _ in range(10):
        await coordinator.async_refresh()
    state = hass.states.get(entity_id)
    assert state.state == "off"
    assert state.attributes["assumed_state"]
    assert state.attributes["thinq_report"] == "standby"
    assert state.attributes["thinq_timestamp_ms"] == STAMP
    assert state.attributes["current_temperature"] is None
    assert hass.states.get(watts.entity_id).state == "unknown"
    assert hass.states.get(inlet.entity_id).state == "unknown"
    assert all(c.args[1] == "allEventEnable" for c in write.await_args_list)

    read.return_value = {
        "snapshot": {**IDLE, "timestamp": STAMP + 1, POWER: 1, WATTS: 1900}
    }
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "heat"
    assert not hass.states.get(entity_id).attributes.get("assumed_state")
    assert float(hass.states.get(watts.entity_id).state) == 1900
    assert float(hass.states.get(inlet.entity_id).state) == 17


@pytest.mark.parametrize("pump", [("AWHP", IDLE)], indirect=True)
@pytest.mark.parametrize("failure", ["offline", "timeout", "empty"])
async def test_standby_cannot_recover_from_disconnect(hass, pump, failure):
    entity_id, coordinator, read, _ = pump
    if failure == "offline":
        read.return_value = {"snapshot": {**IDLE, "online": False}}
        await coordinator.async_refresh()
    else:
        read.return_value = {"snapshot": {}}
        read.side_effect = TimeoutError if failure == "timeout" else None
        for _ in range(MAX_DISC_COUNT):
            await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.side_effect = None
    read.return_value = {"snapshot": IDLE}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.return_value = {"snapshot": {**IDLE, "timestamp": STAMP + 1}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "off"


@pytest.mark.parametrize(
    "pump", [("AWHP", {**HEATING, "timestamp": STAMP})], indirect=True
)
async def test_actual_setpoint_requires_a_later_thinq_observation(hass, pump):
    entity_id, coordinator, read, write = pump

    def state():
        return hass.states.get(entity_id).attributes

    await hass.services.async_call(
        "climate",
        "set_temperature",
        {"entity_id": entity_id, "temperature": 45},
        blocking=True,
    )
    assert state()["temperature"] == 42
    assert state()["thinq_commands"]["target"] == "pending"
    # A cached pre-command observation cannot confirm a matching target.
    for stamp, value in ((STAMP + 1, 45), (int(time() * 1000) + 500, 42)):
        read.return_value = {"snapshot": {**HEATING, TARGET: value, "timestamp": stamp}}
        await coordinator.async_refresh()
        assert state()["thinq_commands"]["target"] == "pending"
    read.return_value = {
        "snapshot": {**HEATING, TARGET: 45, "timestamp": int(time() * 1000) + 1000}
    }
    await coordinator.async_refresh()
    assert state()["thinq_commands"]["target"] == "confirmed"
    assert state()["temperature"] == 45
    assert len([c for c in write.await_args_list if c.args[1] == "basicCtrl"]) == 1


@pytest.mark.parametrize(
    "pump", [("AWHP", {**IDLE, "timestamp": STAMP - 7200000})], indirect=True
)
async def test_restart_does_not_refresh_old_measurements(hass, pump):
    entity_id, coordinator, read, _ = pump
    attrs = hass.states.get(entity_id).attributes
    assert attrs["thinq_report"] == "standby"
    assert attrs["current_temperature"] is None
    assert attrs["assumed_state"]
    read.return_value = {"snapshot": {**IDLE, "timestamp": STAMP}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).attributes["current_temperature"] == 19


@pytest.mark.parametrize(
    "pump", [("AWHP", {**HEATING, "timestamp": STAMP - 7200000})], indirect=True
)
async def test_restart_cannot_publish_expired_heat(hass, pump):
    entity_id, coordinator, read, _ = pump
    assert hass.states.get(entity_id).state == "unavailable"
    read.return_value = {"snapshot": {**HEATING, "timestamp": STAMP}}
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "heat"


@pytest.mark.parametrize("pump", [("AWHP", IDLE)], indirect=True)
async def test_suspect_idle_watts_not_used_as_consumption(hass, pump):
    entity_id, coordinator, read, _ = pump
    watts = next(
        s
        for s in hass.states.async_all("sensor")
        if s.attributes.get("unit_of_measurement") == "W"
    )
    for minute in (1, 6, 11, 16, 21):
        stamp = STAMP + minute * 60000
        with patch(
            "custom_components.smartthinq_sensors.wideq.devices.awhp.time",
            return_value=stamp / 1000,
        ):
            read.return_value = {
                "snapshot": {
                    **IDLE,
                    "timestamp": stamp,
                    WATTS: 2607,
                    INLET: 15 + minute / 10,
                }
            }
            await coordinator.async_refresh()
    assert hass.states.get(entity_id).attributes["thinq_power"] == "suspect"
    assert hass.states.get(watts.entity_id).state == "unknown"
    for val, expected in [
        (None, None),
        (-1, None),
        ("invalid", None),
        (float("inf"), None),
        (0, 0),
        (27, 27),
    ]:
        stamp += 1000
        with patch(
            "custom_components.smartthinq_sensors.wideq.devices.awhp.time",
            return_value=stamp / 1000,
        ):
            read.return_value = {"snapshot": {**IDLE, "timestamp": stamp, WATTS: val}}
            await coordinator.async_refresh()
        result = hass.states.get(watts.entity_id).state
        if expected is None:
            assert result == "unknown"
        else:
            assert float(result) == expected


@pytest.mark.parametrize("pump", [("AWHP", {})], indirect=True)
async def test_probes_appear_once_after_offline_startup(hass, pump):
    _, coordinator, read, _ = pump
    for offset in range(3):
        read.return_value = {
            "snapshot": {**IDLE, "timestamp": STAMP + offset, WATTS: 1300, POWER: 1}
        }
        await coordinator.async_refresh()
        await hass.async_block_till_done()
        watts = [
            s
            for s in hass.states.async_all("sensor")
            if s.attributes.get("unit_of_measurement") == "W"
        ]
        assert len(watts) == 1
        assert float(watts[0].state) == 1300


@pytest.mark.parametrize("pump", [("AWHP", IDLE)], indirect=True)
async def test_start_is_not_proof_of_heating(hass, pump):
    entity_id, coordinator, read, write = pump
    await hass.services.async_call(
        "climate",
        "set_hvac_mode",
        {"entity_id": entity_id, "hvac_mode": "heat"},
        blocking=True,
    )
    state = hass.states.get(entity_id)
    assert state.state == "off"
    assert state.attributes["thinq_commands"] == {
        "operation": "pending",
        "mode": "pending",
    }
    await coordinator.async_refresh()
    assert (
        hass.states.get(entity_id).attributes["thinq_commands"]["operation"]
        == "pending"
    )
    read.return_value = {
        "snapshot": {**HEATING, "timestamp": int(time() * 1000) + 1000}
    }
    await coordinator.async_refresh()
    state = hass.states.get(entity_id)
    assert state.state == "heat"
    assert state.attributes["thinq_commands"] == {
        "operation": "confirmed",
        "mode": "confirmed",
    }
    assert state.attributes["water_heating_trend"] == "unknown"
    assert [c.args[3] for c in write.await_args_list if c.args[1] == "basicCtrl"] == [
        POWER,
        OP_MODE,
    ]


@pytest.mark.parametrize("pump", [("AWHP", IDLE)], indirect=True)
async def test_setpoint_does_not_postpone_the_next_poll(hass, pump):
    entity_id, coordinator, read, write = pump
    with patch.object(
        coordinator, "async_set_updated_data", wraps=coordinator.async_set_updated_data
    ) as reschedule:
        read.reset_mock()
        for value in (41, 42, 43):
            await hass.services.async_call(
                "climate",
                "set_temperature",
                {"entity_id": entity_id, "temperature": value},
                blocking=True,
            )
        reschedule.assert_not_called()
        read.assert_not_awaited()
        assert write.await_count == 3
        assert hass.states.get(entity_id).attributes["temperature"] == IDLE[TARGET]
        assert (
            hass.states.get(entity_id).attributes["thinq_commands"]["target"]
            == "pending"
        )
    read.return_value = {
        "snapshot": {**IDLE, TARGET: 43, "timestamp": int(time() * 1000) + 1000}
    }
    await coordinator.async_refresh()
    assert (
        hass.states.get(entity_id).attributes["thinq_commands"]["target"] == "confirmed"
    )


@pytest.mark.parametrize("pump", [("AWHP", IDLE)], indirect=True)
async def test_partial_report_cannot_confirm_a_matching_setpoint(hass, pump):
    entity_id, coordinator, read, _ = pump
    await hass.services.async_call(
        "climate",
        "set_temperature",
        {"entity_id": entity_id, "temperature": 45},
        blocking=True,
    )
    stamp = int(time() * 1000) + 1000
    read.return_value = {
        "snapshot": {
            **IDLE,
            POWER: 1,
            OP_MODE: "invalid",
            TARGET: 45,
            "timestamp": stamp,
        }
    }
    await coordinator.async_refresh()
    assert hass.states.get(entity_id).state == "unavailable"
    read.return_value = {"snapshot": {**IDLE, POWER: 1, TARGET: 45, "timestamp": stamp}}
    await coordinator.async_refresh()
    state = hass.states.get(entity_id)
    assert state.state == "heat"
    assert state.attributes["thinq_commands"]["target"] == "unconfirmed"


@pytest.mark.parametrize("pump", [("AWHP", IDLE, "AWHP_019101_WW")], indirect=True)
async def test_two_circuit_confirmation_and_water_measurements(hass, pump):
    entity, coordinator, read, write = pump
    await hass.services.async_call(
        "climate",
        "set_hvac_mode",
        {"entity_id": entity, "hvac_mode": "heat"},
        blocking=True,
    )
    writes = [c.args for c in write.await_args_list if c.args[1] == "basicCtrl"]
    assert [c[3] for c in writes] == [POWER, OP_MODE]
    assert int(writes[0][4]) == 257
    assert hass.states.get(entity).state == "off"
    stamp = int(time() * 1000)
    for i, (second, outlet, acknowledgement, trend) in enumerate(
        (
            (0, 20, "pending", "observing"),
            (1, 23, "confirmed", "observing"),
            (1, 27, "confirmed", "rising"),
        )
    ):
        read.return_value = {
            "snapshot": {
                **HEATING,
                "timestamp": stamp + 1000 * (i + 1),
                "online": True,
                INLET: 18,
                OUTLET: outlet,
                "airState.2nd.operation": second,
                "airState.diagCode": 0,
                "airState.miscFuncState.hotWater": 0,
            }
        }
        await coordinator.async_refresh()
        state = hass.states.get(entity)
        assert state.state == "heat"
        assert state.attributes["thinq_commands"]["operation"] == acknowledgement
        assert state.attributes["water_heating_trend"] == trend
    await coordinator.async_refresh()
    state = hass.states.get(entity)
    assert state.attributes["thinq_report"] == "replayed"
    assert state.attributes["water_heating_trend"] == "unknown"
    assert state.attributes.get("current_temperature") is None
    assert [c.args for c in write.await_args_list if c.args[1] == "basicCtrl"] == writes


@pytest.mark.parametrize("start", [True, False], ids=["start", "stop"])
@pytest.mark.parametrize("pump", [("AWHP", IDLE, "AWHP_019101_WW")], indirect=True)
async def test_duplicate_operation_between_report_and_poll(hass, pump, start):
    """Two controller cycles can run before Home Assistant polls LG again."""
    entity, coordinator, read, write = pump
    origin = int(time() * 1000)
    base = {
        **HEATING,
        "online": True,
        "airState.diagCode": 0,
        "airState.miscFuncState.hotWater": 0,
    }
    second = "airState.2nd.operation"
    read.return_value = {
        "snapshot": {
            **base,
            POWER: int(not start),
            second: int(not start),
            "timestamp": origin - 1000,
        }
    }
    await coordinator.async_refresh()
    prefix = "custom_components.smartthinq_sensors.wideq.devices"
    for delay in (0, 120):
        with patch(f"{prefix}.ac.time", return_value=origin / 1000 + delay):
            await hass.services.async_call(
                "climate",
                "set_hvac_mode" if start else "turn_off",
                {"entity_id": entity, **({"hvac_mode": "heat"} if start else {})},
                blocking=True,
            )
        state = hass.states.get(entity)
        assert state.state == ("off" if start else "heat")
        assert state.attributes["thinq_commands"]["operation"] == "pending"
    calls = len(write.await_args_list)
    assert [c.args[3] for c in write.await_args_list if c.args[1] == "basicCtrl"] == (
        [POWER, OP_MODE] if start else [POWER]
    )
    read.return_value = {
        "snapshot": {
            **base,
            POWER: int(start),
            second: int(start),
            "timestamp": origin + 500,
        }
    }
    with patch(f"{prefix}.awhp.time", return_value=origin / 1000 + 145):
        await coordinator.async_refresh()
    state = hass.states.get(entity)
    assert state.state == ("heat" if start else "off")
    assert state.attributes["thinq_commands"]["operation"] == "confirmed"
    # Polling renews ThinQ monitoring but must not send any new controls.
    assert all(c.args[1] == "allEventEnable" for c in write.await_args_list[calls:])


@pytest.fixture
def retry_timers():
    """Capture only the integration's timers, never the HA scheduler."""
    calls = []

    def schedule(hass, delay, callback):
        cancel = Mock(return_value=None)
        calls.append((delay, callback, cancel))
        return cancel

    with patch(
        "custom_components.smartthinq_sensors.async_call_later",
        new=schedule,
        create=True,
    ):
        yield calls


@pytest.mark.parametrize("stage", ["connect", "model", "language", "empty_model"])
async def test_startup_retry_recovers_pump_without_commands(hass, retry_timers, stage):
    """Retry a failed startup with a fresh client, using real HA reloads."""
    entry = pump_entry(hass)
    failed = pump_client("AWHP", IDLE, "AWHP_019101_WW")
    healthy = pump_client("AWHP", IDLE, "AWHP_019101_WW")
    if stage == "model":
        failed.model_url_info.side_effect = TimeoutError()
    elif stage == "language":
        failed.local_lang_pack.side_effect = ConnectionResetError()
    elif stage == "empty_model":
        failed.model_url_info.side_effect = [None]
    first = TimeoutError() if stage == "connect" else failed
    with patch(
        "custom_components.smartthinq_sensors.LGEAuthentication.create_client_from_token",
        side_effect=[first, healthy],
    ) as connect:
        assert await hass.config_entries.async_setup(entry.entry_id)
        try:
            await hass.async_block_till_done()
            assert not hass.states.async_all("climate")
            [number] = hass.states.async_all("number")
            assert len(retry_timers) == 1
            if stage != "connect":
                failed.close.assert_awaited_once()
                failed.session.device_v2_controls.assert_not_awaited()
            await hass.services.async_call(
                "number",
                "set_value",
                {"entity_id": number.entity_id, "value": 480},
                blocking=True,
            )
            await hass.async_block_till_done()
            delay, retry, cancel = retry_timers[0]
            assert delay == 60
            cancel.assert_not_called()
            retry(None)
            await hass.async_block_till_done()
            assert connect.await_count == 2
            [entity] = hass.states.async_all("climate")
            assert entity.state == "off"
            [number] = hass.states.async_all("number")
            assert float(number.state) == 480
            [pump] = hass.data[DOMAIN][LGE_DEVICES][DeviceType.AC]
            assert pump.coordinator.update_interval.total_seconds() == 480
            assert len(retry_timers) == 1
            assert all(
                call.args[1] == "allEventEnable"
                for call in healthy.session.device_v2_controls.await_args_list
            )
            healthy.close.assert_not_awaited()
        finally:
            await hass.config_entries.async_unload(entry.entry_id)
    healthy.close.assert_awaited_once()


async def test_startup_retry_backoff_and_cancel(hass, retry_timers):
    """Slow down during an outage and cancel on unload, even for a queued callback."""
    entry = pump_entry(hass)
    with patch(
        "custom_components.smartthinq_sensors.LGEAuthentication.create_client_from_token",
        side_effect=TimeoutError(),
    ) as connect:
        assert await hass.config_entries.async_setup(entry.entry_id)
        try:
            for index, seconds in enumerate((60, 120, 240, 480, 900, 900)):
                await hass.async_block_till_done()
                assert len(retry_timers) == index + 1
                delay, retry, cancel = retry_timers[-1]
                assert delay == seconds
                assert connect.await_count == index + 1
                if index < 5:
                    retry(None)
                    retry(None)
        finally:
            await hass.config_entries.async_unload(entry.entry_id)
        cancel.assert_called_once()
        retry(None)
        await hass.async_block_till_done()
        assert connect.await_count == 6


async def test_manual_recovery_cancels_stale_retry(hass, retry_timers):
    entry = pump_entry(hass)
    client = pump_client("AWHP", IDLE, "AWHP_019101_WW")
    with patch(
        "custom_components.smartthinq_sensors.LGEAuthentication.create_client_from_token",
        side_effect=[TimeoutError(), client],
    ) as connect:
        assert await hass.config_entries.async_setup(entry.entry_id)
        try:
            await hass.async_block_till_done()
            _, retry, cancel = retry_timers[0]
            assert await hass.config_entries.async_reload(entry.entry_id)
            cancel.assert_called_once()
            retry(None)
            await hass.async_block_till_done()
            assert connect.await_count == 2
            assert len(hass.states.async_all("climate")) == 1
        finally:
            await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("error", [UseOfficialAPIError(code=9012), ValueError()])
async def test_non_transient_setup_failure_does_not_retry(hass, retry_timers, error):
    entry = pump_entry(hass)
    with patch(
        "custom_components.smartthinq_sensors.LGEAuthentication.create_client_from_token",
        side_effect=error,
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        try:
            await hass.async_block_till_done()
            assert not retry_timers
        finally:
            await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("pump", [("AWHP", IDLE, "AWHP_019101_WW")], indirect=True)
@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        (UseOfficialAPIError(code=9006), "rejected", "official_api_required"),
        (UseOfficialAPIError(code=9012), "rejected", "official_api_required"),
        (TimeoutError(), "unconfirmed", "communication_error"),
    ],
)
async def test_failed_target_replaces_old_confirmation(
    hass, pump, error, status, reason
):
    """The last accepted 30 °C must not acknowledge a failed request for 40 °C."""
    entity, coordinator, read, write = pump

    async def set_target(target):
        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": entity, "temperature": target},
            blocking=True,
        )

    await set_target(30)
    read.return_value = {
        "snapshot": {**IDLE, TARGET: 30, "timestamp": int(time() * 1000) + 100}
    }
    await coordinator.async_refresh()
    assert hass.states.get(entity).attributes["thinq_commands"]["target"] == "confirmed"

    write.reset_mock()
    read.reset_mock()
    write.side_effect = error
    with pytest.raises(type(error)):
        await set_target(40)
    write.assert_awaited_once()
    read.assert_not_awaited()
    attrs = hass.states.get(entity).attributes
    assert attrs["temperature"] == 30
    assert attrs["thinq_commands"] == {"target": status}
    assert attrs["thinq_command_errors"] == {"target": reason}
    assert coordinator.last_update_success

    # A subsequent poll is free to observe a manual change. It must not
    # retry or reinterpret the rejected write as a successful command.
    write.side_effect = None
    read.return_value = {
        "snapshot": {**IDLE, TARGET: 40, "timestamp": int(time() * 1000) + 200}
    }
    await coordinator.async_refresh()
    attrs = hass.states.get(entity).attributes
    assert attrs["temperature"] == 40
    assert attrs["thinq_commands"]["target"] == status
    assert sum(c.args[1] == "basicCtrl" for c in write.await_args_list) == 1
    await set_target(38)
    attrs = hass.states.get(entity).attributes
    assert "thinq_command_errors" not in attrs
    assert attrs["thinq_commands"]["target"] == "pending"
    read.return_value = {
        "snapshot": {**IDLE, TARGET: 38, "timestamp": int(time() * 1000) + 300}
    }
    await coordinator.async_refresh()
    assert hass.states.get(entity).attributes["thinq_commands"]["target"] == "confirmed"


@pytest.mark.parametrize("pump", [("AWHP", IDLE, "AWHP_019101_WW")], indirect=True)
@pytest.mark.parametrize("start", [True, False], ids=["on", "off"])
async def test_rejected_operation_can_be_requested_again(hass, pump, start):
    entity, coordinator, read, write = pump
    if not start:
        read.return_value = {
            "snapshot": {
                **IDLE,
                POWER: 1,
                "airState.2nd.operation": 1,
                "timestamp": STAMP + 1,
            }
        }
        await coordinator.async_refresh()
    write.reset_mock()
    mode = {"hvac_mode": "heat"} if start else {}
    args = (
        "climate",
        "set_hvac_mode" if start else "turn_off",
        {"entity_id": entity, **mode},
    )
    write.side_effect = UseOfficialAPIError(code=9012)
    with pytest.raises(UseOfficialAPIError):
        await hass.services.async_call(*args, blocking=True)
    write.assert_awaited_once()
    state = hass.states.get(entity)
    assert state.state == ("off" if start else "heat")
    assert state.attributes["thinq_commands"] == {"operation": "rejected"}
    write.side_effect = None
    await hass.services.async_call(*args, blocking=True)
    assert sum(c.args[3] == POWER for c in write.await_args_list) == 2
    state = hass.states.get(entity)
    assert "thinq_command_errors" not in state.attributes
    assert state.attributes["thinq_commands"]["operation"] == "pending"


@pytest.mark.parametrize("pump", [("AWHP", IDLE, "AWHP_019101_WW")], indirect=True)
async def test_partial_start_retries_only_rejected_mode(hass, pump):
    entity, _, _, write = pump
    args = ("climate", "set_hvac_mode", {"entity_id": entity, "hvac_mode": "heat"})
    write.side_effect = [{}, UseOfficialAPIError(code=9006)]
    with pytest.raises(UseOfficialAPIError):
        await hass.services.async_call(*args, blocking=True)
    state = hass.states.get(entity)
    assert state.attributes["thinq_commands"] == {
        "operation": "pending",
        "mode": "rejected",
    }
    assert state.state == "off"
    write.side_effect = None
    await hass.services.async_call(*args, blocking=True)
    assert [c.args[3] for c in write.await_args_list] == [POWER, OP_MODE, OP_MODE]
    assert "thinq_command_errors" not in hass.states.get(entity).attributes


@pytest.mark.parametrize(
    "pump",
    [
        (
            "AWHP",
            {
                **HEATING,
                "airState.2nd.operation": 1,
                "online": True,
                "airState.diagCode": 0,
                "timestamp": STAMP,
            },
            "AWHP_019101_WW",
        )
    ],
    indirect=True,
)
async def test_heat_can_reverse_pending_stop_before_next_poll(hass, pump):
    """The last heat report must not swallow a new demand after an accepted stop."""
    entity, _, _, write = pump
    await hass.services.async_call(
        "climate", "turn_off", {"entity_id": entity}, blocking=True
    )
    assert hass.states.get(entity).state == "heat"
    await hass.services.async_call(
        "climate",
        "set_hvac_mode",
        {"entity_id": entity, "hvac_mode": "heat"},
        blocking=True,
    )
    assert [(c.args[3], int(c.args[4])) for c in write.await_args_list] == [
        (POWER, 0),
        (POWER, 257),
        (OP_MODE, 4),
    ]
