"""Home Assistant availability and command handling for ThinQ heat pumps."""

from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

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


@pytest.fixture
async def pump(hass, request):
    """Run the integration with the ThinQ session replaced at the network boundary."""

    def enum(values):
        return {"data_type": "enum", "value_mapping": values}

    model_type, initial, *model_name = getattr(request, "param", ("AWHP", HEATING))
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
            "modelName": model_name[0] if model_name else "test",
        }
    )
    client = SimpleNamespace(
        emulation=False,
        has_devices=True,
        devices=[device],
        close=AsyncMock(),
        refresh_auth=AsyncMock(),
        model_url_info=AsyncMock(side_effect=[model, {}, {}]),
        local_lang_pack=AsyncMock(return_value={}),
        session=SimpleNamespace(get_device_v2_settings=read, device_v2_controls=write),
    )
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
    assert sum(c.args[3] == POWER for c in write.await_args_list) == 2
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
