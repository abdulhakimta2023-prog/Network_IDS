"""Offline packet replay through flow construction, feature extraction and IDS."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from backend.app.services.flow_builder import (
    FlowBuilder,
    FlowRecord,
    PacketObservation,
)
from backend.app.services.cic_feature_extractor import CICFeatureExtractor
from backend.app.services.inference import IDSService


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCHEMA_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "step20k_one_class_svm"
    / "one_class_svm_metadata.json"
)

SUPPORTED_MODEL_KEYS = {
    "primary_linear_kernel_svc",
    "secondary_linear_svm",
    "independent_one_class_svm",
}

SUPPORTED_PCAP_SUFFIXES = {".pcap", ".pcapng", ".cap"}


class OfflineReplayRunner:
    """Replay packet observations or a PCAP file without creating alerts.

    Alert logging is deliberately disabled in every inference call.
    Packet payload bytes are never retained by this adapter.
    """

    def __init__(
        self,
        flow_builder: FlowBuilder | None = None,
        feature_extractor: CICFeatureExtractor | None = None,
        ids_service: IDSService | None = None,
    ) -> None:
        self.flow_builder = (
            flow_builder if flow_builder is not None else FlowBuilder()
        )
        self.feature_extractor = (
            feature_extractor
            if feature_extractor is not None
            else CICFeatureExtractor(DEFAULT_SCHEMA_PATH)
        )
        self.ids_service = (
            ids_service if ids_service is not None else IDSService()
        )

    @staticmethod
    def _check_model_key(model_key: str) -> None:
        if model_key not in SUPPORTED_MODEL_KEYS:
            allowed = ", ".join(sorted(SUPPORTED_MODEL_KEYS))
            raise ValueError(
                f"Unsupported model_key {model_key!r}. Allowed: {allowed}"
            )

    def _predict_flow(
        self,
        flow: FlowRecord,
        *,
        model_key: str,
        source_split: str,
        true_label: str | int | None,
    ) -> dict:
        features = self.feature_extractor.extract(flow)
        self.feature_extractor.validate(features)

        prediction = self.ids_service.predict_frozen_single(
            features,
            model_key=model_key,
            flow_id=flow.flow_id,
            source_split=source_split,
            true_label=true_label,
            log_alert=False,
        )

        return {
            "flow_id": flow.flow_id,
            "features": features,
            "prediction": prediction,
        }

    def _run_observations(
        self,
        observations: Iterable[PacketObservation],
        *,
        mode: str,
        model_key: str,
        source_split: str,
        true_label: str | int | None,
        flush: bool,
    ) -> dict:
        self._check_model_key(model_key)

        records: list[dict] = []
        observation_count = 0

        for observation in observations:
            if not isinstance(observation, PacketObservation):
                raise TypeError(
                    "Every replay item must be a PacketObservation; "
                    f"received {type(observation).__name__}."
                )

            observation_count += 1

            completed_flows = self.flow_builder.add_packet(observation)

            for flow in completed_flows:
                records.append(
                    self._predict_flow(
                        flow,
                        model_key=model_key,
                        source_split=source_split,
                        true_label=true_label,
                    )
                )

        if flush:
            for flow in self.flow_builder.flush():
                records.append(
                    self._predict_flow(
                        flow,
                        model_key=model_key,
                        source_split=source_split,
                        true_label=true_label,
                    )
                )

        return {
            "mode": mode,
            "input_observations": observation_count,
            "processed_flows": len(records),
            "pending_active_flows": self.flow_builder.active_flow_count,
            "alert_logging_enabled": False,
            "records": records,
        }

    def replay_observations(
        self,
        observations: Iterable[PacketObservation],
        *,
        model_key: str = "primary_linear_kernel_svc",
        source_split: str = "offline_replay",
        true_label: str | int | None = None,
        flush: bool = True,
    ) -> dict:
        """Replay already-decoded packet observations."""

        if observations is None:
            raise TypeError("observations cannot be None.")

        return self._run_observations(
            observations,
            mode="observations",
            model_key=model_key,
            source_split=source_split,
            true_label=true_label,
            flush=flush,
        )

    @staticmethod
    def _packet_to_observation(packet) -> PacketObservation | None:
        """Convert a Scapy IPv4/IPv6 TCP/UDP packet to metadata only."""

        try:
            from scapy.layers.inet import IP, TCP, UDP
            from scapy.layers.inet6 import IPv6
        except ImportError as exc:
            raise RuntimeError(
                "PCAP replay requires Scapy. Install it in this project's "
                "virtual environment before replaying PCAP files."
            ) from exc

        if packet.haslayer(IP):
            ip_layer = packet.getlayer(IP)
            source_ip = str(ip_layer.src)
            destination_ip = str(ip_layer.dst)

            declared_length = getattr(ip_layer, "len", None)
            packet_length = (
                int(declared_length)
                if declared_length is not None and int(declared_length) > 0
                else len(ip_layer)
            )
            protocol = int(ip_layer.proto)

        elif packet.haslayer(IPv6):
            ip_layer = packet.getlayer(IPv6)
            source_ip = str(ip_layer.src)
            destination_ip = str(ip_layer.dst)

            payload_length_field = getattr(ip_layer, "plen", None)
            packet_length = (
                40 + int(payload_length_field)
                if payload_length_field is not None
                and int(payload_length_field) > 0
                else len(ip_layer)
            )
            protocol = int(ip_layer.nh)

        else:
            return None

        if packet.haslayer(TCP):
            transport = packet.getlayer(TCP)
            protocol = 6
            tcp_flags = int(transport.flags)
            tcp_window = int(transport.window)
            seq_number = int(transport.seq)
            ack_number = int(transport.ack)
            source_port = int(transport.sport)
            destination_port = int(transport.dport)
            dataofs = getattr(transport, "dataofs", None)
            header_length = int(dataofs) * 4 if dataofs is not None and int(dataofs) >= 5 else 20

        elif packet.haslayer(UDP):
            transport = packet.getlayer(UDP)
            protocol = 17
            tcp_flags = 0
            tcp_window = -1
            seq_number = None
            ack_number = None
            source_port = int(transport.sport)
            destination_port = int(transport.dport)
            header_length = 8

        else:
            return None

        payload_length = len(bytes(transport.payload))

        timestamp_us = int(round(float(packet.time) * 1_000_000))

        return PacketObservation(
            timestamp_us=timestamp_us,
            src_ip=source_ip,
            dst_ip=destination_ip,
            src_port=source_port,
            dst_port=destination_port,
            protocol=protocol,
            packet_length=packet_length,
            header_length=header_length,
            tcp_flags=tcp_flags,
            tcp_window=tcp_window,
            payload_length=payload_length,
            seq_number=seq_number,
            ack_number=ack_number,
        )

    def replay_pcap(
        self,
        pcap_path: str | Path,
        *,
        model_key: str = "primary_linear_kernel_svc",
        source_split: str = "offline_pcap_replay",
        true_label: str | int | None = None,
        flush: bool = True,
    ) -> dict:
        """Stream a PCAP/PCAPNG file through the same offline pipeline.

        Only IPv4/IPv6 TCP and UDP packets are converted. Other packets are
        counted as unsupported and skipped.
        """

        path = Path(pcap_path)

        if not path.is_file():
            raise FileNotFoundError(f"PCAP file not found: {path}")

        if path.suffix.lower() not in SUPPORTED_PCAP_SUFFIXES:
            raise ValueError(
                "Unsupported capture extension. Use .pcap, .pcapng or .cap."
            )

        self._check_model_key(model_key)

        try:
            from scapy.utils import PcapReader
        except ImportError as exc:
            raise RuntimeError(
                "PCAP replay requires Scapy. Install it with: "
                "python -m pip install scapy"
            ) from exc

        reader = PcapReader(str(path))
        capture_stats = {
            "captured_packets": 0,
            "unsupported_packets": 0,
        }

        def observations():
            for packet in reader:
                capture_stats["captured_packets"] += 1
                observation = self._packet_to_observation(packet)

                if observation is None:
                    capture_stats["unsupported_packets"] += 1
                    continue

                yield observation

        try:
            result = self._run_observations(
                observations(),
                mode="pcap",
                model_key=model_key,
                source_split=source_split,
                true_label=true_label,
                flush=flush,
            )
        finally:
            reader.close()

        result.update(capture_stats)
        return result
