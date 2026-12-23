"""Unit and compatibility tests for CICFeatureExtractor (Step 4B-4)."""

import math
import pytest

from backend.app.services.cic_feature_extractor import (
    CICFeatureExtractor,
    FLAG_ACK,
    FLAG_CWE,
    FLAG_ECE,
    FLAG_FIN,
    FLAG_PSH,
    FLAG_SYN,
    FLAG_URG,
    load_frozen_feature_columns,
)
from backend.app.services.flow_builder import FlowBuilder, PacketObservation


def _tcp_pkt(
    ts_us: int,
    src_ip: str = "10.0.0.1",
    dst_ip: str = "10.0.0.2",
    src_port: int = 50000,
    dst_port: int = 443,
    payload: int = 0,
    hdr: int = 20,
    flags: int = FLAG_ACK,
    win: int = 64240,
) -> PacketObservation:
    return PacketObservation(
        timestamp_us=ts_us,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=6,
        packet_length=hdr + payload,
        header_length=hdr,
        tcp_flags=flags,
        tcp_window=win,
        payload_length=payload,
    )


def test_exact_69_feature_order_and_schema():
    ext = CICFeatureExtractor()
    cols = load_frozen_feature_columns()
    builder = FlowBuilder()
    builder.add_packet(_tcp_pkt(1_000_000, payload=6, flags=FLAG_SYN))
    builder.add_packet(_tcp_pkt(1_100_000, payload=6, flags=FLAG_ACK))
    flow = builder.flush()[0]

    feats = ext.extract(flow)
    ext.validate(feats)
    assert len(feats) == 69
    assert list(feats.keys()) == cols
    assert "Fwd URG Flags" in feats
    assert "CWE Flag Count" in feats


def test_verified_cicflowmeter_avg_packet_size_quirk():
    """Empirically verified on train.csv row 0: two 6-byte fwd packets -> mean=6.0, avg=9.0."""
    ext = CICFeatureExtractor()
    builder = FlowBuilder()
    builder.add_packet(_tcp_pkt(1_000_000, payload=6))
    builder.add_packet(_tcp_pkt(1_000_500, payload=6))
    flow = builder.flush()[0]

    feats = ext.extract(flow)
    assert feats["Total Fwd Packets"] == 2.0
    assert feats["Total Backward Packets"] == 0.0
    assert feats["Total Length of Fwd Packets"] == 12.0
    assert feats["Packet Length Mean"] == pytest.approx(6.0)
    assert feats["Average Packet Size"] == pytest.approx(9.0)
    assert feats["Init_Win_bytes_backward"] == -1.0


def test_zero_duration_emits_nan_for_flow_rates():
    ext = CICFeatureExtractor()
    builder = FlowBuilder()
    builder.add_packet(_tcp_pkt(5_000_000, payload=10))
    builder.add_packet(_tcp_pkt(5_000_000, payload=20))
    flow = builder.flush()[0]

    feats = ext.extract(flow)
    assert feats["Flow Duration"] == 0.0
    assert math.isnan(feats["Flow Bytes/s"])
    assert math.isnan(feats["Flow Packets/s"])
    ext.validate(feats)


def test_bidirectional_tcp_flags_headers_windows_and_sample_std():
    ext = CICFeatureExtractor()
    builder = FlowBuilder()
    builder.add_packet(_tcp_pkt(0, payload=10, hdr=32, flags=FLAG_SYN | FLAG_CWE | FLAG_ECE, win=64240))
    builder.add_packet(
        _tcp_pkt(100_000, src_ip="10.0.0.2", dst_ip="10.0.0.1", src_port=443, dst_port=50000, payload=40, hdr=20, flags=FLAG_SYN | FLAG_ACK, win=29200)
    )
    builder.add_packet(_tcp_pkt(300_000, payload=30, hdr=20, flags=FLAG_PSH | FLAG_URG | FLAG_FIN, win=64240))
    flow = builder.flush()[0]

    feats = ext.extract(flow)
    assert feats["Destination Port"] == 443.0
    assert feats["Flow Duration"] == 300_000.0
    assert feats["Total Fwd Packets"] == 2.0
    assert feats["Total Backward Packets"] == 1.0
    assert feats["Down/Up Ratio"] == 0.0  # floor(1/2) == 0
    assert feats["Fwd Header Length"] == 52.0
    assert feats["Bwd Header Length"] == 20.0
    assert feats["min_seg_size_forward"] == 20.0
    assert feats["act_data_pkt_fwd"] == 2.0
    assert feats["Init_Win_bytes_forward"] == 64240.0
    assert feats["Init_Win_bytes_backward"] == 29200.0
    assert feats["Fwd PSH Flags"] == 1.0
    assert feats["Fwd URG Flags"] == 1.0
    assert feats["SYN Flag Count"] == 2.0
    assert feats["CWE Flag Count"] == 1.0
    assert feats["ECE Flag Count"] == 1.0
    assert feats["FIN Flag Count"] == 1.0
    # Sample std (ddof=1) of [10, 30] is sqrt(200) ~= 14.1421356
    assert feats["Fwd Packet Length Std"] == pytest.approx(math.sqrt(200.0))
    assert feats["Flow IAT Mean"] == pytest.approx(150_000.0)


def test_udp_uses_minus_one_windows_and_zero_tcp_flags():
    ext = CICFeatureExtractor()
    builder = FlowBuilder()
    builder.add_packet(
        PacketObservation(
            timestamp_us=1_000_000, src_ip="10.0.0.1", dst_ip="8.8.8.8",
            src_port=55555, dst_port=53, protocol=17, packet_length=40,
            header_length=8, payload_length=32,
        )
    )
    builder.add_packet(
        PacketObservation(
            timestamp_us=1_020_000, src_ip="8.8.8.8", dst_ip="10.0.0.1",
            src_port=53, dst_port=55555, protocol=17, packet_length=80,
            header_length=8, payload_length=72,
        )
    )
    flow = builder.flush()[0]
    feats = ext.extract(flow)
    assert feats["Init_Win_bytes_forward"] == -1.0
    assert feats["Init_Win_bytes_backward"] == -1.0
    assert feats["SYN Flag Count"] == 0.0
    assert feats["Down/Up Ratio"] == 1.0


def test_active_idle_five_second_threshold():
    ext = CICFeatureExtractor()
    builder = FlowBuilder(idle_timeout_us=120_000_000)
    # Active burst: 0 -> 1s (active=1s), then 8s idle gap (1s -> 9s), then pkt at 9.5s
    builder.add_packet(_tcp_pkt(0, payload=5))
    builder.add_packet(_tcp_pkt(1_000_000, payload=5))
    builder.add_packet(_tcp_pkt(9_000_000, payload=5))
    builder.add_packet(_tcp_pkt(9_500_000, payload=5))
    flow = builder.flush()[0]

    feats = ext.extract(flow)
    assert feats["Active Mean"] == pytest.approx(1_000_000.0)
    assert feats["Active Min"] == pytest.approx(1_000_000.0)
    assert feats["Active Max"] == pytest.approx(1_000_000.0)
    assert feats["Idle Mean"] == pytest.approx(8_000_000.0)
    assert feats["Idle Min"] == pytest.approx(8_000_000.0)
    assert feats["Idle Max"] == pytest.approx(8_000_000.0)


def test_frozen_pipeline_accepts_extracted_69_features():
    from backend.app.services.inference import IDSService

    svc = IDSService()
    assert svc.frozen_ready is True

    ext = CICFeatureExtractor()
    builder = FlowBuilder()
    builder.add_packet(_tcp_pkt(0, dst_port=443, payload=100, flags=FLAG_SYN))
    builder.add_packet(
        _tcp_pkt(50_000, src_ip="10.0.0.2", dst_ip="10.0.0.1", src_port=443, dst_port=50000, payload=200, flags=FLAG_SYN | FLAG_ACK)
    )
    flow = builder.flush()[0]
    feats = ext.extract(flow)
    ext.validate(feats)

    res = svc.predict_frozen_single(feats, flow_id=flow.flow_id, log_alert=False)
    assert res["path"] == "step20k_frozen"
    assert res["predicted_label"] in {"BENIGN", "ATTACK"}
    assert set(res["model_votes"].keys()) == {
        "primary_linear_kernel_svc",
        "secondary_linear_svm",
        "independent_one_class_svm",
    }
