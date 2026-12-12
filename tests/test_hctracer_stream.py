"""Tests for the streaming hcTracer adapter (multi-GB captures).

hcTracer timestamps and durations are NANOSECONDS; expectations below use ns
inputs and assert milliseconds (ns / 1e6), matching the vendor schema.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from infiniprofiler.adapters.hctracer_stream import (
    api_class,
    attribute_window,
    extract_window,
    is_device_query,
    iter_events,
)


def _api(name, ts, dur, tid=7):
    return {"ph": "X", "ts": ts, "dur": dur, "pid": 1, "tid": tid,
            "name": name, "args": {"ret": 0, "co_id": ts % 1000}}


def _kern(name, ts, dur, grid=(8, 1, 1)):
    return {"ph": "X", "ts": ts, "dur": dur, "pid": 2, "name": name,
            "args": {"grid": {"x": grid[0], "y": 1, "z": 1}, "co_id": ts % 1000,
                     "device_id": 0, "submit_ts": ts}}


def _memcpy(ts, dur, nbytes):
    return {"ph": "X", "ts": ts, "dur": dur, "pid": 3, "name": "memcpy H2D",
            "args": {"copy_kind": 1, "bytes": nbytes, "src_kind": 3, "dst_kind": 3}}


def _meta():
    return {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "rank0"}}


def _write_trace(path: Path, events) -> Path:
    path.write_text(json.dumps({"traceEvents": list(events)}), encoding="utf-8")
    return path


def test_api_class_taxonomy():
    assert api_class("hcStreamSynchronize") == "sync"
    assert api_class("hcEventQuery") == "sync"
    assert api_class("hcLaunchKernel") == "launch"
    assert api_class("hcModuleLaunchKernel") == "launch"
    assert api_class("hcStreamBeginCapture") == "graph"
    assert api_class("hcMemcpyAsync") == "memcpy_async"
    assert api_class("hcEventCreateWithFlags") == "event"
    assert api_class("hcMemFree") == "alloc"
    assert api_class("hcGetDevice") == "other"
    assert is_device_query("hcPointerGetAttribute")
    assert not is_device_query("hcLaunchKernel")


def test_iter_events_normal(tmp_path: Path):
    p = _write_trace(tmp_path / "t.json",
                     [_meta(), _api("hcGetDevice", 100, 5), _kern("k", 200, 300)])
    events = list(iter_events(p))
    assert [e["ph"] for e in events] == ["M", "X", "X"]


def test_iter_events_truncated_tail(tmp_path: Path):
    good = json.dumps({"traceEvents": [_meta(), _api("hcGetDevice", 100, 5)]})
    # a half-written final event at EOF (tracer still running / SIGKILLed)
    p = tmp_path / "grown.json"
    p.write_text(good[:-1] + ', {"ph": "X", "ts": 300, "dur": 5', encoding="utf-8")
    # tolerance: every COMPLETE event is yielded; the partial tail is dropped
    events = list(iter_events(p))
    assert len(events) == 2
    assert events[1]["name"] == "hcGetDevice"


def test_extract_window_filters_by_ts_and_keeps_metadata(tmp_path: Path):
    src = _write_trace(tmp_path / "big.json", [
        _meta(),
        _api("hcGetDevice", 100, 5),
        _kern("before", 200, 50),
        _kern("in_window", 300, 400),
        _api("hcStreamSynchronize", 350, 10),
        _kern("after", 900, 50),
    ])
    dst = tmp_path / "win.json"
    stats = extract_window(src, dst, t0_ns=250, t1_ns=800)
    assert stats == {"scanned": 6, "kept": 3}  # meta + ts300 + ts350
    doc = json.loads(dst.read_text(encoding="utf-8"))
    names = [e.get("name") for e in doc["traceEvents"]]
    assert "process_name" in names          # metadata always kept
    assert "in_window" in names             # ts == 300 in [250, 800)
    assert "before" not in names            # ts == 200 < 250
    assert "after" not in names             # ts == 900 >= 800


def test_attribute_window_host_device_sync_split(tmp_path: Path):
    # window 2 ms (2e6 ns). One decode step: launch submit -> kernel -> sync.
    events = [
        _meta(),
        _api("hcLaunchKernel", 0, 700_000),                   # HOST 0.7 ms
        _kern("gemm", 700_000, 900_000),                      # DEVICE 0.9 ms
        _api("hcStreamSynchronize", 1_600_700, 80_000),       # SYNC 0.08 ms
        _api("hcGetDevice", 1_680_700, 3_000),                # pure query
        _api("hcPointerGetAttribute", 1_683_700, 2_000),
        _memcpy(1_686_000, 4_000, 512),
    ]
    out = attribute_window(events, window_s=0.002)
    assert out["host_api"]["calls"] == 4
    assert out["host_api"]["classes"]["launch"]["calls"] == 1
    assert out["sync"]["calls"] == 1
    # disjoint intervals: 0.7 launch + 0.08 sync + 0.003 + 0.002 queries = 0.785
    assert out["host_api"]["any_api_covered_ms"] == pytest.approx(0.785, abs=0.01)
    assert out["device"]["kernel_busy_ms"] == pytest.approx(0.9, abs=0.01)
    assert out["device"]["memcpy_bytes"] == 512
    assert out["pure_query_api"]["calls"] == 2
    assert out["pure_query_api"]["share_of_api_calls_pct"] == 50.0
    assert out["device"]["top_kernels"][0]["name"] == "gemm"


def test_attribute_window_union_not_double_count(tmp_path: Path):
    # two overlapping kernels on different streams: busy = union, not sum
    # [0, 1.0 ms) and [0.5, 1.5 ms) -> union 1.5 ms (sum would be 2.0)
    events = [_meta(),
              _kern("a", 0, 1_000_000),
              _kern("b", 500_000, 1_000_000)]
    out = attribute_window(events, window_s=0.001)
    assert out["device"]["kernel_calls"] == 2
    assert out["device"]["kernel_busy_ms"] == pytest.approx(1.5, abs=0.01)


def test_attribute_window_empty(tmp_path: Path):
    out = attribute_window([], window_s=2.0)
    assert out["host_api"]["calls"] == 0
    assert out["pure_query_api"]["share_of_api_calls_pct"] == 0.0
    assert out["device"]["kernel_busy_ms"] == 0.0


def test_end_to_end_stream_then_attribute(tmp_path: Path):
    # 50 decode steps, 1 ms apart: launch (0.7 ms) -> gemm (0.9 ms) -> sync.
    events = [_meta()] + [
        ev for i in range(50)
        for ev in (_api("hcLaunchKernel", i * 1_000_000, 700_000),
                   _kern("gemm", i * 1_000_000 + 700_000, 900_000),
                   _api("hcStreamSynchronize", i * 1_000_000 + 1_600_700, 5_000))
    ]
    src = _write_trace(tmp_path / "cap.json", events)
    dst = tmp_path / "win.json"
    extract_window(src, dst, t0_ns=0, t1_ns=50_000_000)
    out = attribute_window(iter_events(dst), window_s=50.0)
    assert out["host_api"]["classes"]["launch"]["calls"] == 50
    # kernels do not overlap across steps: union = 50 * 0.9 ms = 45.0 ms
    assert out["device"]["kernel_busy_ms"] == pytest.approx(45.0, abs=0.5)
