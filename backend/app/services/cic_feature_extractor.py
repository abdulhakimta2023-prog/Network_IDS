"""CICFlowMeter-compatible 69-feature extractor for Network_IDS.

Converts a completed bidirectional FlowRecord (header metadata only — zero
packet payload bytes) into the exact 69-feature dictionary expected by the
frozen Step 20K SVM and One-Class SVM pipelines.

Empirically verified CIC-IDS2017 / CICFlowMeter behaviors reproduced here:
  - Timestamps and IATs are in microseconds (1 s = 1,000,000 us).
  - Standard deviation / variance use sample statistics (ddof=1), or 0.0 when
    fewer than two observations exist.
  - Zero-duration flows emit float('nan') for Flow Bytes/s and Flow Packets/s
    so each frozen pipeline's SimpleImputer(strategy='median') handles them
    identically to the cleaned CIC-IDS2017 training data.
  - Init_Win_bytes_forward / Init_Win_bytes_backward use -1 when non-TCP or
    when no packet exists in that direction.
  - Down/Up Ratio uses integer floor division: floor(bwd_pkts / fwd_pkts).
  - Avg Fwd/Bwd Segment Size equal Fwd/Bwd Packet Length Mean.
  - Subflow Fwd/Bwd Packets and Bytes equal the corresponding Total counts.
  - Active/Idle bursts split on consecutive packet IAT > 5,000,000 us (5 s).
  - CICFlowMeter first-packet length quirk (empirically verified on train.csv):
    the first packet's payload length is pushed twice into flowLengthStats
    (n = total_pkts + 1), and Average Packet Size = sum(flowLengthStats) / total_pkts
    (equivalently Packet Length Mean * (total_pkts + 1) / total_pkts).

Note on approximations / limits:
  - header_length relies on the capture adapter supplying L4 header length
    in bytes (e.g., TCP dataofs * 4, UDP 8, else 0).
  - FlowRecord does not store payload bytes; payload_length must be supplied
    by the capture adapter as an integer count.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from backend.app.services.flow_builder import FlowRecord, PacketObservation

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCHEMA_PATH = (
    ROOT / "experiments/step20k_one_class_svm/one_class_svm_metadata.json"
)

ACTIVE_IDLE_THRESHOLD_US = 5_000_000
TCP_PROTOCOL = 6

# Standard TCP header flag bitmask positions
FLAG_FIN = 0x01
FLAG_SYN = 0x02
FLAG_RST = 0x04
FLAG_PSH = 0x08
FLAG_ACK = 0x10
FLAG_URG = 0x20
FLAG_ECE = 0x40
FLAG_CWE = 0x80  # CWR bit in RFC 3168; labeled "CWE Flag Count" in CIC-IDS2017


def load_frozen_feature_columns(schema_path: Path = DEFAULT_SCHEMA_PATH) -> list[str]:
    """Load the authoritative 69-feature list in exact training order (BOM-safe)."""
    data = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    cols = list(data["feature_columns"])
    if len(cols) != 69 or len(set(cols)) != 69:
        raise RuntimeError(f"Expected 69 unique feature columns, found {len(cols)}.")
    return cols


def _stats(values: list[float]) -> tuple[float, float, float, float, float]:
    """Return (total, min, max, mean, sample_std) with 0.0 fallbacks."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    total = float(sum(values))
    vmin = float(min(values))
    vmax = float(max(values))
    mean = total / len(values)
    std = float(statistics.stdev(values)) if len(values) >= 2 else 0.0
    return total, vmin, vmax, mean, std


def _iats(observations: list[PacketObservation]) -> list[float]:
    """Consecutive inter-arrival times in microseconds."""
    if len(observations) < 2:
        return []
    return [
        float(observations[i].timestamp_us - observations[i - 1].timestamp_us)
        for i in range(1, len(observations))
    ]


def _active_idle_times(
    observations: list[PacketObservation],
    threshold_us: int = ACTIVE_IDLE_THRESHOLD_US,
) -> tuple[list[float], list[float]]:
    """Compute Active and Idle burst durations (us) using CICFlowMeter's 5 s rule."""
    if len(observations) < 2:
        return [], []

    active_times: list[float] = []
    idle_times: list[float] = []

    start_active = observations[0].timestamp_us
    end_active = start_active

    for obs in observations[1:]:
        ts = obs.timestamp_us
        if (ts - end_active) > threshold_us:
            active_dur = float(end_active - start_active)
            if active_dur > 0.0:
                active_times.append(active_dur)
            idle_times.append(float(ts - end_active))
            start_active = ts
        end_active = ts

    return active_times, idle_times


def _count_flag(observations: list[PacketObservation], mask: int) -> int:
    return sum(1 for obs in observations if obs.protocol == TCP_PROTOCOL and (obs.tcp_flags & mask))


class CICFeatureExtractor:
    """Extracts the exact 69-feature CIC-IDS2017 schema from a FlowRecord."""

    def __init__(
        self,
        schema_path: Path = DEFAULT_SCHEMA_PATH,
        active_idle_threshold_us: int = ACTIVE_IDLE_THRESHOLD_US,
        reproduce_first_pkt_quirk: bool = True,
    ) -> None:
        self.feature_columns = load_frozen_feature_columns(schema_path)
        self.active_idle_threshold_us = active_idle_threshold_us
        self.reproduce_first_pkt_quirk = reproduce_first_pkt_quirk

    def extract(self, flow: FlowRecord) -> dict[str, float]:
        """Compute all 69 features in exact authoritative metadata order."""
        if not flow.packets:
            raise ValueError(f"FlowRecord {flow.flow_id!r} contains no packets.")

        all_obs = [fp.observation for fp in flow.packets]
        fwd_obs = flow.forward_packets
        bwd_obs = flow.backward_packets

        duration_us = float(flow.duration_us)
        if duration_us < 0.0:
            raise ValueError(f"Negative flow duration for {flow.flow_id!r}: {duration_us}")
        duration_s = duration_us / 1_000_000.0

        total_pkts = len(all_obs)
        fwd_count = len(fwd_obs)
        bwd_count = len(bwd_obs)

        fwd_lens = [float(o.payload_length) for o in fwd_obs]
        bwd_lens = [float(o.payload_length) for o in bwd_obs]
        all_lens = [float(o.payload_length) for o in all_obs]

        fwd_total_bytes, fwd_min, fwd_max, fwd_mean, fwd_std = _stats(fwd_lens)
        bwd_total_bytes, bwd_min, bwd_max, bwd_mean, bwd_std = _stats(bwd_lens)

        # Reproduce CICFlowMeter's verified first-packet length duplication quirk
        if self.reproduce_first_pkt_quirk:
            flow_len_samples = [all_lens[0]] + all_lens
        else:
            flow_len_samples = all_lens
        flow_len_sum, pkt_min, pkt_max, pkt_mean, pkt_std = _stats(flow_len_samples)
        pkt_var = (
            float(statistics.variance(flow_len_samples))
            if len(flow_len_samples) >= 2
            else 0.0
        )
        avg_pkt_size = flow_len_sum / total_pkts

        # Flow / directional rates
        if duration_us > 0.0:
            flow_bytes_s = (fwd_total_bytes + bwd_total_bytes) / duration_s
            flow_pkts_s = total_pkts / duration_s
            fwd_pkts_s = fwd_count / duration_s
            bwd_pkts_s = bwd_count / duration_s
        else:
            flow_bytes_s = math.nan
            flow_pkts_s = math.nan
            fwd_pkts_s = 0.0
            bwd_pkts_s = 0.0

        # Inter-arrival times (us)
        _, flow_iat_min, flow_iat_max, flow_iat_mean, flow_iat_std = _stats(_iats(all_obs))
        fwd_iat_tot, fwd_iat_min, fwd_iat_max, fwd_iat_mean, fwd_iat_std = _stats(_iats(fwd_obs))
        bwd_iat_tot, bwd_iat_min, bwd_iat_max, bwd_iat_mean, bwd_iat_std = _stats(_iats(bwd_obs))

        # Header features
        fwd_header_len = float(sum(o.header_length for o in fwd_obs))
        bwd_header_len = float(sum(o.header_length for o in bwd_obs))
        min_seg_fwd = float(min(o.header_length for o in fwd_obs)) if fwd_obs else 0.0
        act_data_pkt_fwd = float(sum(1 for o in fwd_obs if o.payload_length > 0))

        # TCP initial window sizes (-1 sentinel when non-TCP or no packet in direction)
        init_win_fwd = (
            float(fwd_obs[0].tcp_window)
            if fwd_obs and fwd_obs[0].protocol == TCP_PROTOCOL
            else -1.0
        )
        init_win_bwd = (
            float(bwd_obs[0].tcp_window)
            if bwd_obs and bwd_obs[0].protocol == TCP_PROTOCOL
            else -1.0
        )

        # Down/Up ratio (CICFlowMeter integer floor division)
        down_up_ratio = float(bwd_count // fwd_count) if fwd_count > 0 else 0.0

        # Active / Idle burst statistics (5 s threshold)
        active_times, idle_times = _active_idle_times(
            all_obs, threshold_us=self.active_idle_threshold_us
        )
        _, act_min, act_max, act_mean, act_std = _stats(active_times)
        _, idle_min, idle_max, idle_mean, idle_std = _stats(idle_times)

        values: dict[str, float] = {
            "Destination Port": float(flow.dst_port),
            "Flow Duration": duration_us,
            "Total Fwd Packets": float(fwd_count),
            "Total Backward Packets": float(bwd_count),
            "Total Length of Fwd Packets": fwd_total_bytes,
            "Total Length of Bwd Packets": bwd_total_bytes,
            "Fwd Packet Length Max": fwd_max,
            "Fwd Packet Length Min": fwd_min,
            "Fwd Packet Length Mean": fwd_mean,
            "Fwd Packet Length Std": fwd_std,
            "Bwd Packet Length Max": bwd_max,
            "Bwd Packet Length Min": bwd_min,
            "Bwd Packet Length Mean": bwd_mean,
            "Bwd Packet Length Std": bwd_std,
            "Flow Bytes/s": flow_bytes_s,
            "Flow Packets/s": flow_pkts_s,
            "Flow IAT Mean": flow_iat_mean,
            "Flow IAT Std": flow_iat_std,
            "Flow IAT Max": flow_iat_max,
            "Flow IAT Min": flow_iat_min,
            "Fwd IAT Total": fwd_iat_tot,
            "Fwd IAT Mean": fwd_iat_mean,
            "Fwd IAT Std": fwd_iat_std,
            "Fwd IAT Max": fwd_iat_max,
            "Fwd IAT Min": fwd_iat_min,
            "Bwd IAT Total": bwd_iat_tot,
            "Bwd IAT Mean": bwd_iat_mean,
            "Bwd IAT Std": bwd_iat_std,
            "Bwd IAT Max": bwd_iat_max,
            "Bwd IAT Min": bwd_iat_min,
            "Fwd PSH Flags": float(_count_flag(fwd_obs, FLAG_PSH)),
            "Fwd URG Flags": float(_count_flag(fwd_obs, FLAG_URG)),
            "Fwd Header Length": fwd_header_len,
            "Bwd Header Length": bwd_header_len,
            "Fwd Packets/s": fwd_pkts_s,
            "Bwd Packets/s": bwd_pkts_s,
            "Min Packet Length": pkt_min,
            "Max Packet Length": pkt_max,
            "Packet Length Mean": pkt_mean,
            "Packet Length Std": pkt_std,
            "Packet Length Variance": pkt_var,
            "FIN Flag Count": float(_count_flag(all_obs, FLAG_FIN)),
            "SYN Flag Count": float(_count_flag(all_obs, FLAG_SYN)),
            "RST Flag Count": float(_count_flag(all_obs, FLAG_RST)),
            "PSH Flag Count": float(_count_flag(all_obs, FLAG_PSH)),
            "ACK Flag Count": float(_count_flag(all_obs, FLAG_ACK)),
            "URG Flag Count": float(_count_flag(all_obs, FLAG_URG)),
            "CWE Flag Count": float(_count_flag(all_obs, FLAG_CWE)),
            "ECE Flag Count": float(_count_flag(all_obs, FLAG_ECE)),
            "Down/Up Ratio": down_up_ratio,
            "Average Packet Size": avg_pkt_size,
            "Avg Fwd Segment Size": fwd_mean,
            "Avg Bwd Segment Size": bwd_mean,
            "Subflow Fwd Packets": float(fwd_count),
            "Subflow Fwd Bytes": fwd_total_bytes,
            "Subflow Bwd Packets": float(bwd_count),
            "Subflow Bwd Bytes": bwd_total_bytes,
            "Init_Win_bytes_forward": init_win_fwd,
            "Init_Win_bytes_backward": init_win_bwd,
            "act_data_pkt_fwd": act_data_pkt_fwd,
            "min_seg_size_forward": min_seg_fwd,
            "Active Mean": act_mean,
            "Active Std": act_std,
            "Active Max": act_max,
            "Active Min": act_min,
            "Idle Mean": idle_mean,
            "Idle Std": idle_std,
            "Idle Max": idle_max,
            "Idle Min": idle_min,
        }

        # Enforce exact 69-feature contract & ordering
        if set(values.keys()) != set(self.feature_columns):
            missing = set(self.feature_columns) - set(values.keys())
            extra = set(values.keys()) - set(self.feature_columns)
            raise RuntimeError(f"Feature schema mismatch: missing={missing}, extra={extra}")

        return {col: values[col] for col in self.feature_columns}

    def validate(self, features: dict[str, Any]) -> None:
        """Validate exact 69 keys, exact order, and no infinite values."""
        if list(features.keys()) != self.feature_columns:
            raise ValueError("Feature dict keys or ordering do not match frozen 69-feature schema.")
        for k, v in features.items():
            if not isinstance(v, (int, float)):
                raise ValueError(f"Feature {k!r} must be numeric, got {type(v).__name__}.")
            if math.isinf(v):
                raise ValueError(f"Feature {k!r} is infinite.")
