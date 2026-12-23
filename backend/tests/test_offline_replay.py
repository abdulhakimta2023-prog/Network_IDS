from pathlib import Path
import importlib.util

import pytest

from backend.app.services.flow_builder import (
    FlowBuilder,
    PacketObservation,
)
from backend.app.services.cic_feature_extractor import CICFeatureExtractor
from backend.app.services.offline_replay import (
    DEFAULT_SCHEMA_PATH,
    OfflineReplayRunner,
)


class FakeIDSService:
    def __init__(self):
        self.calls = []

    def predict_frozen_single(self, features, **kwargs):
        self.calls.append({
            "features": features,
            **kwargs,
        })
        return {
            "flow_id": kwargs["flow_id"],
            "predicted_label": "BENIGN",
            "is_attack": False,
        }


def make_packet(
    timestamp_us,
    *,
    src_ip="192.0.2.10",
    dst_ip="198.51.100.20",
    src_port=51000,
    dst_port=443,
    flags=0x02,
):
    return PacketObservation(
        timestamp_us=timestamp_us,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=6,
        packet_length=60,
        header_length=40,
        tcp_flags=flags,
        tcp_window=64240,
        payload_length=20,
        seq_number=1000 + timestamp_us,
        ack_number=0,
    )


def make_runner(idle_timeout_us=1_000_000):
    fake_ids = FakeIDSService()
    extractor = CICFeatureExtractor(DEFAULT_SCHEMA_PATH)

    runner = OfflineReplayRunner(
        flow_builder=FlowBuilder(idle_timeout_us=idle_timeout_us),
        feature_extractor=extractor,
        ids_service=fake_ids,
    )
    return runner, fake_ids


def test_observation_replay_extracts_69_features_and_predicts_without_alerts():
    runner, fake_ids = make_runner()

    packets = [
        make_packet(1_000_000),
        make_packet(
            1_100_000,
            src_ip="198.51.100.20",
            dst_ip="192.0.2.10",
            src_port=443,
            dst_port=51000,
            flags=0x12,
        ),
    ]

    result = runner.replay_observations(packets)

    assert result["mode"] == "observations"
    assert result["input_observations"] == 2
    assert result["processed_flows"] == 1
    assert result["pending_active_flows"] == 0
    assert result["alert_logging_enabled"] is False
    assert len(result["records"]) == 1

    record = result["records"][0]
    assert len(record["features"]) == 69
    assert len(set(record["features"])) == 69
    assert len(fake_ids.calls) == 1

    call = fake_ids.calls[0]
    assert call["log_alert"] is False
    assert call["model_key"] == "primary_linear_kernel_svc"
    assert call["source_split"] == "offline_replay"
    assert call["true_label"] is None
    assert call["flow_id"] == record["flow_id"]


def test_idle_gap_finalizes_previous_flow_and_flushes_last_flow():
    runner, fake_ids = make_runner(idle_timeout_us=100_000)

    packets = [
        make_packet(1_000_000),
        make_packet(1_200_000),
    ]

    result = runner.replay_observations(packets)

    assert result["processed_flows"] == 2
    assert len(fake_ids.calls) == 2
    assert result["pending_active_flows"] == 0


def test_empty_observation_stream_returns_zero_flows():
    runner, fake_ids = make_runner()

    result = runner.replay_observations([])

    assert result["input_observations"] == 0
    assert result["processed_flows"] == 0
    assert result["records"] == []
    assert fake_ids.calls == []


def test_replay_rejects_non_packet_observation():
    runner, _ = make_runner()

    with pytest.raises(TypeError, match="PacketObservation"):
        runner.replay_observations([{"timestamp_us": 1}])


def test_replay_rejects_unknown_model_key():
    runner, _ = make_runner()

    with pytest.raises(ValueError, match="Unsupported model_key"):
        runner.replay_observations(
            [make_packet(1_000_000)],
            model_key="unknown_model",
        )


def test_pcap_replay_rejects_missing_file(tmp_path):
    runner, _ = make_runner()

    missing = tmp_path / "missing.pcap"

    with pytest.raises(FileNotFoundError):
        runner.replay_pcap(missing)


def test_pcap_replay_rejects_unsupported_extension(tmp_path):
    runner, _ = make_runner()

    wrong_extension = tmp_path / "capture.txt"
    wrong_extension.write_text("not a capture", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported capture extension"):
        runner.replay_pcap(wrong_extension)


def test_pcap_replay_reports_clear_error_when_scapy_is_unavailable(tmp_path):
    if importlib.util.find_spec("scapy") is not None:
        pytest.skip("Scapy is installed; this test covers the absent-dependency case.")

    runner, _ = make_runner()

    capture = tmp_path / "empty.pcap"
    capture.write_bytes(b"not a real PCAP")

    with pytest.raises(RuntimeError, match="requires Scapy"):
        runner.replay_pcap(capture)


def test_default_schema_file_exists():
    assert DEFAULT_SCHEMA_PATH.is_file()


def _install_fake_scapy(monkeypatch):
    import sys
    import types

    class _IP:
        pass

    class _IPv6:
        pass

    class _TCP:
        pass

    class _UDP:
        pass

    inet = types.ModuleType("scapy.layers.inet")
    inet.IP = _IP
    inet.TCP = _TCP
    inet.UDP = _UDP

    inet6 = types.ModuleType("scapy.layers.inet6")
    inet6.IPv6 = _IPv6

    layers = types.ModuleType("scapy.layers")
    scapy = types.ModuleType("scapy")

    monkeypatch.setitem(sys.modules, "scapy", scapy)
    monkeypatch.setitem(sys.modules, "scapy.layers", layers)
    monkeypatch.setitem(sys.modules, "scapy.layers.inet", inet)
    monkeypatch.setitem(sys.modules, "scapy.layers.inet6", inet6)
    return _IP, _IPv6, _TCP, _UDP


class _FakePacket:
    def __init__(self, layers_map, pkt_time=10.5):
        self._layers = layers_map
        self.time = pkt_time

    def haslayer(self, cls):
        return cls in self._layers

    def getlayer(self, cls):
        return self._layers[cls]


def test_tcp_header_length_excludes_ip_header_and_includes_options(monkeypatch):
    import types

    IP, _, TCP, _ = _install_fake_scapy(monkeypatch)
    # 20-byte IPv4 + 32-byte TCP (dataofs=8) + 10-byte payload = 62 bytes total
    ip_layer = types.SimpleNamespace(src="192.0.2.1", dst="198.51.100.2", len=62, proto=6)
    tcp_layer = types.SimpleNamespace(
        sport=50000, dport=443, flags=0x18, window=64240,
        seq=100, ack=200, dataofs=8, payload=b"0123456789",
    )
    obs = OfflineReplayRunner._packet_to_observation(_FakePacket({IP: ip_layer, TCP: tcp_layer}))
    assert obs is not None
    assert obs.packet_length == 62
    assert obs.header_length == 32   # L4 TCP header ONLY (not 52)
    assert obs.payload_length == 10


def test_udp_header_length_is_8_bytes_not_ip_plus_udp(monkeypatch):
    import types

    IP, _, _, UDP = _install_fake_scapy(monkeypatch)
    # 20-byte IPv4 + 8-byte UDP + 12-byte payload = 40 bytes total
    ip_layer = types.SimpleNamespace(src="192.0.2.1", dst="8.8.8.8", len=40, proto=17)
    udp_layer = types.SimpleNamespace(sport=55555, dport=53, payload=b"abcdefghijkl")
    obs = OfflineReplayRunner._packet_to_observation(_FakePacket({IP: ip_layer, UDP: udp_layer}))
    assert obs is not None
    assert obs.packet_length == 40
    assert obs.header_length == 8    # L4 UDP header ONLY (not 28)
    assert obs.payload_length == 12
    assert obs.tcp_window == -1
    assert obs.tcp_flags == 0


def test_ipv6_tcp_without_dataofs_defaults_to_20_byte_header(monkeypatch):
    import types

    _, IPv6, TCP, _ = _install_fake_scapy(monkeypatch)
    # 40-byte IPv6 + 20-byte TCP + 5-byte payload = 65 bytes total
    ipv6_layer = types.SimpleNamespace(src="2001:db8::1", dst="2001:db8::2", plen=25, nh=6)
    tcp_layer = types.SimpleNamespace(
        sport=49152, dport=80, flags=0x02, window=29200,
        seq=1, ack=0, payload=b"hello",
    )
    obs = OfflineReplayRunner._packet_to_observation(_FakePacket({IPv6: ipv6_layer, TCP: tcp_layer}))
    assert obs is not None
    assert obs.packet_length == 65
    assert obs.header_length == 20   # L4 TCP header ONLY (not 60)
    assert obs.payload_length == 5
