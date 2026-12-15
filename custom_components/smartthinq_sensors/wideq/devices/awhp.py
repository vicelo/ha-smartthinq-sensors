"""Read-only assessment of ThinQ 2 air-to-water reports, in native LG units."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import time

# The default poll interval is five minutes. Require multiple distinct reports;
# a local refresh, an acknowledgement or a cached reply is never a new sample.
CLOCK_SKEW_MS = 300_000
OBSERVATION_MS = 20 * 60_000
MAX_SAMPLE_GAP_MS = 10 * 60_000 + 30_000
OPERATION = "airState.operation"
SECOND_OPERATION = "airState.2nd.operation"
ALL_ON = 257
COMMAND_FIELDS = {
    OPERATION: "operation",
    "airState.opMode": "mode",
    "airState.tempState.target": "target",
    "airState.tempState.hotWaterTarget": "hot_water_target",
    "airState.miscFuncState.hotWater": "hot_water",
}
POWER = "airState.energy.onCurrent"
INLET = "airState.tempState.inWaterCurrent"
OUTLET = "airState.tempState.outWaterCurrent"
TARGET = "airState.tempState.target"


def number(value) -> float | None:
    """Parse a numeric LG field without treating missing data as zero."""
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if isfinite(result) else None


@dataclass
class Command:
    """Track the observation window separately from request ordering."""

    value: float
    issued: int
    last_issued: int
    status: str = "pending"


class HeatPumpReports:
    """Keep clock and command evidence across temporary device status resets."""

    def __init__(self, *, split_operation: bool = False) -> None:
        self._split_operation = split_operation
        self.timestamp: int | None = None
        self.kind = "missing"
        self.commands: dict[str, Command] = {}
        self.heating = "unknown"
        self.power = "unknown"
        self._baseline: tuple[int, float, float, int] | None = None
        self._idle_watts: tuple[int, float] | None = None
        self._last_idle = False
        self._disconnected = False

    @property
    def stale(self) -> bool:
        """Whether instantaneous readings must be withheld."""
        return self.kind not in ("fresh", "unclocked")

    def sent(self, key: str, value, issued: int) -> None:
        """Track an accepted command, never overwrite a measured field."""
        requested = float(value)
        previous = self.commands.get(key)
        if previous and previous.last_issued > issued:
            # A late response cannot replace a newer request. An intervening
            # reversal does break a run of otherwise identical requests.
            if (
                previous.status == "pending"
                and previous.issued < issued
                and previous.value != requested
            ):
                previous.issued = previous.last_issued
            return
        if (
            self._split_operation
            and key == OPERATION
            and requested in (0, ALL_ON)
            and previous
            and previous.status == "pending"
            and previous.value == requested
            and issued - previous.issued < OBSERVATION_MS
        ):
            # The controller can repeat the same demand before our next poll.
            # Keep both the original evidence threshold and its timeout.
            previous.last_issued = issued
            return
        self.commands[key] = Command(requested, issued, issued)

    def missed(self, reason: str = "missing") -> None:
        """An absence of evidence breaks the observation period."""
        self.kind = reason
        self._baseline = None
        if reason != "standby":
            self._idle_watts = None
        self.heating = self.power = "unknown"
        self._check_commands({}, int(time() * 1000))

    def disconnected(self) -> None:
        """Only a newer report may clear a confirmed disconnect."""
        self._disconnected = True
        self.missed("disconnected")
        for cmd in self.commands.values():
            if cmd.status == "pending":
                cmd.status = "unconfirmed"

    def _operation(self, data: dict) -> float | None:
        """Normalize the split report only on the two-circuit AWHP."""
        primary = number(data.get(OPERATION))
        if not self._split_operation:
            return primary
        if data.get("online") is not True or number(data.get("airState.diagCode")) != 0:
            return None
        if SECOND_OPERATION not in data:
            # Only the native ALL_ON value is self-contained.
            return ALL_ON if primary == ALL_ON else None
        secondary = number(data[SECOND_OPERATION])
        if primary in (1, ALL_ON) and secondary == 1:
            return ALL_ON
        if primary in (0, 1) and secondary == 0:
            return primary
        return None

    def _water_circuits(self, data: dict) -> int | None:
        """Count active circuits for the primary water trend, not room demand."""
        if not self._split_operation:
            return 1 if number(data.get(SECOND_OPERATION, 0)) == 0 else None
        if (
            SECOND_OPERATION not in data
            or number(data.get("airState.miscFuncState.hotWater")) != 0
            or number(data.get("airState.miscFuncState.awhpTempSwitch")) != 1
        ):
            return None
        operation = self._operation(data)
        if operation == ALL_ON:
            return 2
        return 1 if operation == 1 else None

    def _check_commands(self, data: dict, now: int) -> None:
        for key, cmd in self.commands.items():
            if cmd.status != "pending":
                continue
            if now - cmd.issued >= OBSERVATION_MS:
                cmd.status = "unconfirmed"
            elif (
                self.timestamp
                and self.timestamp > cmd.issued
                and (
                    self._operation(data) if key == OPERATION else number(data.get(key))
                )
                == cmd.value
            ):
                cmd.status = "confirmed"

    @staticmethod
    def _idle(data: dict) -> bool:
        return (
            data.get("online") is True
            and number(data.get("airState.operation")) == 0
            and number(data.get("airState.miscFuncState.hotWater", 0)) == 0
            and number(data.get("airState.2nd.operation", 0)) == 0
            and number(data.get("airState.diagCode", 0)) == 0
        )

    def accept(self, data: dict, *, valid_operation: bool = True) -> bool:
        """Accept only advancing observations. Standby can repeat an old clock."""
        now = int(time() * 1000)
        stamp = number(data.get("timestamp"))
        if data.get("online") is False:
            if stamp and stamp.is_integer() and 1e12 <= stamp <= now + CLOCK_SKEW_MS:
                self.timestamp = max(int(stamp), self.timestamp or 0)
            self.disconnected()
            return False
        if (
            stamp is None
            or not stamp.is_integer()
            or not 1e12 <= stamp <= now + CLOCK_SKEW_MS
        ):
            # Keep supporting models without a clock, but never confirm a
            # command or recover a clocked device with an unclocked payload.
            self.missed("unclocked" if self.timestamp is None else "invalid")
            return self.timestamp is None

        stamp = int(stamp)
        idle = self._idle(data)
        if self.timestamp is not None and stamp <= self.timestamp:
            standby = (
                stamp == self.timestamp
                and idle
                and self._last_idle
                and not self._disconnected
            )
            self.missed("standby" if standby else "replayed")
            return False

        if not valid_operation:
            # A matching target in a broken report cannot acknowledge a write.
            # Do not consume the timestamp of a partial LG reply.
            self.disconnected()
            return False

        if now - stamp >= OBSERVATION_MS:
            # A restart must not make an hours-old heating report look new.
            if not idle or self._disconnected:
                self.missed("expired")
                return False
            self.timestamp = stamp
            self._last_idle = True
            self.missed("standby")
            return True

        if self.timestamp is None or stamp - self.timestamp > MAX_SAMPLE_GAP_MS:
            self._baseline = None
        self.timestamp = stamp
        self._last_idle = idle
        self._disconnected = False
        self.kind = "fresh"
        self._check_commands(data, now)
        self._observe_power(data, idle, stamp)
        return True

    def _observe_power(self, data: dict, idle: bool, stamp: int) -> None:
        watts = number(data.get(POWER))
        self.power = "measured" if watts is not None and watts >= 0 else "unknown"
        if not idle or watts is None or watts <= 50:
            self._idle_watts = None
        elif not self._idle_watts or self._idle_watts[1] != watts:
            self._idle_watts = (stamp, watts)
        elif stamp - self._idle_watts[0] >= OBSERVATION_MS:
            # A constant high reading through sustained standby is suspect,
            # not evidence that consumption is zero.
            self.power = "suspect"

    def observe_heat(self, data: dict, *, water_heat: bool) -> None:
        """Flag a cold, flat water circuit without diagnosing a compressor fault."""
        stamp = self.timestamp
        circuits = self._water_circuits(data)
        inlet, outlet, target = (number(data.get(k)) for k in (INLET, OUTLET, TARGET))
        if (
            self.kind != "fresh"
            or stamp is None
            or not water_heat
            or inlet is None
            or outlet is None
            or target is None
            or min(inlet, outlet, target) <= 0
            or number(data.get("airState.miscFuncState.hotWater", 0)) != 0
            or circuits is None
            or number(data.get("airState.diagCode", 0)) != 0
        ):
            self._baseline = None
            self.heating = "unknown"
            return
        if target - outlet < 2:
            self._baseline = None
            self.heating = "near_target"
        elif (
            not self._baseline
            or self._baseline[1] != target
            or self._baseline[3] != circuits
        ):
            self._baseline = (stamp, target, outlet, circuits)
            self.heating = "observing"
        elif outlet - self._baseline[2] >= 1:
            self._baseline = (stamp, target, outlet, circuits)
            self.heating = "rising"
        elif stamp - self._baseline[0] >= OBSERVATION_MS:
            self.heating = "no_rise" if outlet - inlet < 2 else "temperature_difference"
        else:
            self.heating = "observing"

    @property
    def attributes(self) -> dict:
        """Expose stable evidence, not a local clock ticking on every refresh."""
        return {
            "thinq_report": self.kind,
            "thinq_timestamp_ms": self.timestamp,
            "thinq_power": self.power,
            "water_heating_trend": self.heating,
            "thinq_commands": {
                COMMAND_FIELDS[k]: v.status for k, v in self.commands.items()
            },
        }
