"""Privacy-preserving bidirectional network flow construction.

This module accepts packet metadata only. It never accepts or stores
packet payload bytes.

The output is an intermediate flow representation, not a claim of
complete CICFlowMeter feature compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Direction = Literal["forward", "backward"]


@dataclass(frozen=True)
class PacketObservation:
    """Metadata for one captured network packet.

    packet_length should represent the IP packet length used by the
    selected capture adapter. No payload field is intentionally provided.
    """

    timestamp_us: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    packet_length: int
    header_length: int = 0
    tcp_flags: int = 0
    tcp_window: int = -1
    payload_length: int = 0
    seq_number: int | None = None
    ack_number: int | None = None

    def __post_init__(self) -> None:
        if self.timestamp_us < 0:
            raise ValueError("timestamp_us must be non-negative")

        if not self.src_ip or not self.dst_ip:
            raise ValueError("Source and destination IPs are required")

        if not 0 <= self.src_port <= 65535:
            raise ValueError("src_port must be between 0 and 65535")

        if not 0 <= self.dst_port <= 65535:
            raise ValueError("dst_port must be between 0 and 65535")

        if not 0 <= self.protocol <= 255:
            raise ValueError("protocol must be between 0 and 255")

        if self.packet_length < 0:
            raise ValueError("packet_length must be non-negative")

        if self.header_length < 0:
            raise ValueError("header_length must be non-negative")

        if self.payload_length < 0:
            raise ValueError("payload_length must be non-negative")

        if not 0 <= self.tcp_flags <= 255:
            raise ValueError("tcp_flags must be between 0 and 255")


@dataclass(frozen=True)
class FlowPacket:
    """A packet observation together with its flow direction."""

    direction: Direction
    observation: PacketObservation


@dataclass
class FlowRecord:
    """A completed or currently active bidirectional flow."""

    flow_id: str
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    first_seen_us: int
    last_seen_us: int
    packets: list[FlowPacket] = field(default_factory=list)

    @property
    def total_packets(self) -> int:
        return len(self.packets)

    @property
    def forward_packets(self) -> list[PacketObservation]:
        return [
            item.observation
            for item in self.packets
            if item.direction == "forward"
        ]

    @property
    def backward_packets(self) -> list[PacketObservation]:
        return [
            item.observation
            for item in self.packets
            if item.direction == "backward"
        ]

    @property
    def duration_us(self) -> int:
        return self.last_seen_us - self.first_seen_us


@dataclass
class _ActiveFlow:
    """Internal mutable state for an active flow."""

    record: FlowRecord
    forward_endpoint: tuple[str, int]
    backward_endpoint: tuple[str, int]


class FlowBuilder:
    """Build bidirectional network flows from packet metadata.

    The first packet establishes the forward direction.

    The reverse source/destination endpoint pair is classified as
    backward traffic.

    A flow expires when the inactivity gap is strictly greater than
    idle_timeout_us.

    This is an initial flow-construction component. CICFlowMeter-specific
    timeout, flag and feature semantics require separate validation.
    """

    def __init__(self, idle_timeout_us: int = 120_000_000) -> None:
        if idle_timeout_us <= 0:
            raise ValueError("idle_timeout_us must be positive")

        self.idle_timeout_us = idle_timeout_us
        self._active: dict[tuple, _ActiveFlow] = {}
        self._next_flow_number = 1

    @staticmethod
    def _make_key(packet: PacketObservation) -> tuple:
        source = (packet.src_ip, packet.src_port)
        destination = (packet.dst_ip, packet.dst_port)

        endpoints = tuple(sorted((source, destination)))

        return packet.protocol, endpoints

    def _new_flow(
        self,
        packet: PacketObservation,
        key: tuple,
    ) -> _ActiveFlow:
        flow_id = f"live_{self._next_flow_number:08d}"
        self._next_flow_number += 1

        forward_endpoint = (packet.src_ip, packet.src_port)
        backward_endpoint = (packet.dst_ip, packet.dst_port)

        record = FlowRecord(
            flow_id=flow_id,
            src_ip=packet.src_ip,
            dst_ip=packet.dst_ip,
            src_port=packet.src_port,
            dst_port=packet.dst_port,
            protocol=packet.protocol,
            first_seen_us=packet.timestamp_us,
            last_seen_us=packet.timestamp_us,
        )

        active = _ActiveFlow(
            record=record,
            forward_endpoint=forward_endpoint,
            backward_endpoint=backward_endpoint,
        )

        self._active[key] = active
        return active

    def add_packet(
        self,
        packet: PacketObservation,
    ) -> list[FlowRecord]:
        """Add one packet and return flows finalized by this packet."""

        key = self._make_key(packet)
        finalized: list[FlowRecord] = []

        active = self._active.get(key)

        if active is not None:
            gap = packet.timestamp_us - active.record.last_seen_us

            if gap < 0:
                raise ValueError(
                    "Out-of-order packet timestamp for active flow"
                )

            if gap > self.idle_timeout_us:
                finalized.append(active.record)
                del self._active[key]
                active = None

        if active is None:
            active = self._new_flow(packet, key)

        endpoint = (packet.src_ip, packet.src_port)

        if endpoint == active.forward_endpoint:
            direction: Direction = "forward"
        elif endpoint == active.backward_endpoint:
            direction = "backward"
        else:
            raise ValueError("Packet endpoints do not match active flow")

        active.record.packets.append(
            FlowPacket(
                direction=direction,
                observation=packet,
            )
        )

        active.record.last_seen_us = packet.timestamp_us

        return finalized

    def expire(self, now_us: int) -> list[FlowRecord]:
        """Finalize flows whose inactivity exceeds the configured timeout."""

        if now_us < 0:
            raise ValueError("now_us must be non-negative")

        finalized: list[FlowRecord] = []

        expired_keys = []

        for key, active in self._active.items():
            if now_us < active.record.last_seen_us:
                continue

            gap = now_us - active.record.last_seen_us

            if gap > self.idle_timeout_us:
                expired_keys.append(key)

        for key in expired_keys:
            active = self._active.pop(key)
            finalized.append(active.record)

        return finalized

    def flush(self) -> list[FlowRecord]:
        """Finalize and return all remaining active flows."""

        finalized = [
            active.record
            for active in self._active.values()
        ]

        self._active.clear()

        return finalized

    @property
    def active_flow_count(self) -> int:
        return len(self._active)
