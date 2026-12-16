"""Tests for merge_naive_dlpti and the host_signals emitter."""

from __future__ import annotations

from pathlib import Path

from infiniprofiler.host_signals import emit
from infiniprofiler.merge_naive_dlpti import merge
from infiniprofiler.models import (
    Capture,
    EngineMetric,
    HostSignal,
    ProfileDocument,
)


def _dlpti_doc(
    provenance: dict | None = None,
    *,
    metrics: list | None = None,
    host_signals: list | None = None,
    warnings: list | None = None,
) -> ProfileDocument:
    return ProfileDocument(
        capture=Capture(
            source="dlpti",
            mode="wrap",
            provenance=dict(provenance or {}),
        ),
        host_signals=list(host_signals or []),
        metrics=list(metrics or []),
        warnings=list(warnings or []),
    )


def _sidecar_doc(
    provenance: dict | None = None,
    *,
    metrics: list | None = None,
    warnings: list | None = None,
) -> ProfileDocument:
    return ProfileDocument(
        capture=Capture(
            source="naive-sidecar",
            mode="sidecar",
            provenance=dict(provenance or {}),
        ),
        metrics=list(metrics or []),
        warnings=list(warnings or []),
    )


def test_merge_preserves_dlpti_source_metrics_and_sources_order():
    dlpti = _dlpti_doc(
        provenance={"activity_count": 5, "input": "x.json"},
        metrics=[EngineMetric(name="cu_bucket_a", candidate=10.0, source="dlpti")],
        host_signals=[HostSignal(family="driver", candidate=3.0, source="dlpti")],
    )
    sidecar = _sidecar_doc(
        provenance={"row_count": 4, "window_id": "w1"},
        metrics=[
            EngineMetric(
                name="cpu_percent",
                candidate=50.0,
                baseline=40.0,
                ratio=1.25,
                source="naive-sidecar",
            )
        ],
    )
    merged = merge(dlpti, sidecar)
    assert merged.capture.source == "dlpti"
    assert merged.capture.mode == "wrap"
    assert [m.name for m in merged.metrics] == ["cu_bucket_a"]
    assert merged.metrics[0].source == "dlpti"
    assert merged.capture.provenance["sources"] == ["dlpti", "naive-sidecar"]
    naive = merged.capture.provenance["naive_sidecar"]
    assert naive["metrics"] == {
        "cpu_percent": {"candidate": 50.0, "baseline": 40.0, "ratio": 1.25}
    }
    assert naive["row_count"] == 4
    assert naive["window_id"] == "w1"
    # dlpti provenance keys are carried through.
    assert merged.capture.provenance["activity_count"] == 5


def test_overlap_warning_below_threshold_only():
    dlpti = _dlpti_doc(
        provenance={
            "activity_start_ns": 0.0,
            "activity_end_ns": 100.0,
        }
    )
    sidecar_in = _sidecar_doc(
        provenance={"window_start_ns": 10.0, "window_end_ns": 20.0}
    )
    sidecar_out = _sidecar_doc(
        provenance={"window_start_ns": 200.0, "window_end_ns": 300.0}
    )
    merged_in = merge(dlpti, sidecar_in, min_overlap=0.9)
    merged_out = merge(dlpti, sidecar_out, min_overlap=0.9)
    assert not any(
        w.startswith("naive_window_not_overlapping_dlpti") for w in merged_in.warnings
    )
    hits = [
        w
        for w in merged_out.warnings
        if w.startswith("naive_window_not_overlapping_dlpti")
    ]
    assert len(hits) == 1
    assert hits[0].startswith("naive_window_not_overlapping_dlpti:0.0")


def test_missing_bounds_warn_but_never_raise():
    dlpti = _dlpti_doc(provenance={})
    sidecar = _sidecar_doc(provenance={"window_start_ns": 0.0})
    merged = merge(dlpti, sidecar)
    assert "naive_window_unknown_dlpti_bounds_missing" in merged.warnings
    assert "naive_window_bounds_missing" in merged.warnings


def test_merged_warnings_include_prefixed_naive_warnings():
    dlpti = _dlpti_doc(
        provenance={"activity_start_ns": 0.0, "activity_end_ns": 100.0},
        warnings=["dlpti_orig"],
    )
    sidecar = _sidecar_doc(
        provenance={"window_start_ns": 0.0, "window_end_ns": 100.0},
        warnings=["sidecar_window_not_matched"],
    )
    merged = merge(dlpti, sidecar)
    assert merged.warnings[0] == "dlpti_orig"
    assert "naive:sidecar_window_not_matched" in merged.warnings


def test_emit_payload_shape_and_naive_flagging():
    dlpti = _dlpti_doc(
        provenance={
            "activity_start_ns": 0.0,
            "activity_end_ns": 100.0,
            "sources": ["dlpti", "naive-sidecar"],
        },
        host_signals=[HostSignal(family="driver", candidate=7.0, source="dlpti")],
        metrics=[EngineMetric(name="cu_bucket_a", candidate=10.0, source="dlpti")],
    )
    sidecar = _sidecar_doc(
        provenance={"row_count": 3, "window_id": "w1"},
        metrics=[
            EngineMetric(
                name="cpu_percent",
                candidate=50.0,
                baseline=None,
                ratio=None,
                source="naive-sidecar",
            )
        ],
    )
    payload = emit(merge(dlpti, sidecar))
    assert set(payload.keys()) == {
        "source",
        "parser",
        "host_signals",
        "compare",
        "note",
    }
    assert payload["parser"] == "dlpti+naive_host_signals"
    assert payload["source"] == "dlpti"
    by_name = {s["name"]: s for s in payload["host_signals"]}
    assert set(by_name) == {"driver", "cu_bucket_a", "cpu_percent"}
    for signal in payload["host_signals"]:
        assert set(signal.keys()) == {
            "name",
            "candidate",
            "baseline",
            "ratio",
            "source",
            "note",
        }
    naive_signal = by_name["cpu_percent"]
    assert naive_signal["source"] == "naive-sidecar"
    assert naive_signal["note"].startswith("L2 host context; not promotion evidence")
    # Single-role parity rule.
    assert naive_signal["ratio"] == 1.0
    assert (
        "single-role absolute totals; dual merge fills InfiniLM/vLLM ratio"
        in naive_signal["note"]
    )
    dlpti_signal = by_name["driver"]
    assert dlpti_signal["ratio"] == 1.0
    assert (
        "single-role absolute totals; dual merge fills InfiniLM/vLLM ratio"
        in dlpti_signal["note"]
    )
    assert payload["compare"] == {}


def test_cli_roundtrip(tmp_path: Path):
    import json

    from infiniprofiler.cli import main

    dlpti_path = tmp_path / "dlpti.json"
    naive_path = tmp_path / "naive.json"
    merged_path = tmp_path / "merged.json"
    signals_path = tmp_path / "signals.json"
    dlpti = _dlpti_doc(
        provenance={
            "activity_start_ns": 0.0,
            "activity_end_ns": 100.0,
            "row_count": None,
        },
        metrics=[EngineMetric(name="cu_bucket_a", candidate=10.0, source="dlpti")],
    )
    dlpti_path.write_text(json.dumps(dlpti.to_dict()), encoding="utf-8")
    sidecar = _sidecar_doc(
        provenance={"row_count": 6, "window_id": "w1", "window_start_ns": 0.0, "window_end_ns": 90.0},
        metrics=[
            EngineMetric(
                name="cpu_percent",
                candidate=50.0,
                baseline=40.0,
                ratio=1.25,
                source="naive-sidecar",
            )
        ],
        warnings=["sidecar_window_not_matched"],
    )
    naive_path.write_text(json.dumps(sidecar.to_dict()), encoding="utf-8")
    assert (
        main(
            [
                "merge-naive-dlpti",
                "--dlpti-profile",
                str(dlpti_path),
                "--naive-profile",
                str(naive_path),
                "--output",
                str(merged_path),
            ]
        )
        == 0
    )
    merged_raw = json.loads(merged_path.read_text(encoding="utf-8"))
    assert merged_raw["capture"]["source"] == "dlpti"
    assert merged_raw["capture"]["provenance"]["sources"] == [
        "dlpti",
        "naive-sidecar",
    ]
    assert [m["name"] for m in merged_raw["metrics"]] == ["cu_bucket_a"]
    assert "naive:sidecar_window_not_matched" in merged_raw["warnings"]
    assert (
        main(
            [
                "host-signals",
                "--profile",
                str(merged_path),
                "--output",
                str(signals_path),
            ]
        )
        == 0
    )
    payload = json.loads(signals_path.read_text(encoding="utf-8"))
    assert set(payload.keys()) == {
        "source",
        "parser",
        "host_signals",
        "compare",
        "note",
    }
    by_name = {s["name"]: s for s in payload["host_signals"]}
    assert by_name["cpu_percent"]["source"] == "naive-sidecar"
