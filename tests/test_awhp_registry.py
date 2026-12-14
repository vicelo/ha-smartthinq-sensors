"""Registry lookups must stay within the current ThinQ configuration."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

from custom_components.smartthinq_sensors import cleanup_orphan_lge_devices
from custom_components.smartthinq_sensors.const import DOMAIN
from custom_components.smartthinq_sensors.diagnostics import _async_device_ha_info


async def test_cleanup_respects_entry_and_legacy_shared_devices(hass):
    keep = SimpleNamespace(
        id="keep",
        identifiers={("other", "123"), (DOMAIN, "pump")},
        config_entry_id="home",
    )
    stale = SimpleNamespace(
        id="stale", identifiers={(DOMAIN, "past")}, config_entry_id="home"
    )
    shared = SimpleNamespace(
        id="shared", identifiers={(DOMAIN, "shared")}, config_entries={"home", "other"}
    )
    registry = Mock()
    with patch(
        "homeassistant.helpers.device_registry.async_get", return_value=registry
    ), patch(
        "homeassistant.helpers.device_registry.async_entries_for_config_entry",
        return_value=[keep, stale, shared],
    ) as entries:
        cleanup_orphan_lge_devices(hass, "home", ["pump"])
    entries.assert_called_once_with(registry, "home")
    registry.async_remove_device.assert_called_once_with("stale")
    registry.async_update_device.assert_called_once_with(
        "shared", remove_config_entry_id="home"
    )
    registry.async_get_device.assert_not_called()


async def test_diagnostics_scope_the_identifier_to_the_owning_entry(hass):
    registry = Mock()
    registry.async_get_device_by_identifier.return_value = None
    with patch(
        "homeassistant.helpers.device_registry.async_get", return_value=registry
    ):
        assert _async_device_ha_info(hass, "home", "pump") is None
    registry.async_get_device_by_identifier.assert_called_once_with(
        (DOMAIN, "pump"), "home"
    )
    registry.async_get_device.assert_not_called()


async def test_empty_inventory_cannot_clear_registry(hass):
    with patch("homeassistant.helpers.device_registry.async_get") as lookup:
        cleanup_orphan_lge_devices(hass, "home", [])
        lookup.assert_not_called()
