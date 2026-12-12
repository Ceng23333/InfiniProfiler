"""Streaming hcTracer reader for multi-GB Chrome-trace captures.

The classic adapter (:mod:`infiniprofiler.adapters.hctracer`) loads the whole
capture with ``Path.read_text``. That fails on production captures — a 4-rank
TP server traced for two minutes produces ~2.7 GB per rank — and on captures
that are *still being written* by a running tracer.

This module keeps the vendor file out of memory:

- :func:`iter_events` streams complete Chrome-trace events one object at a
  time with :meth:`json.JSONDecoder.raw_decode`, tolerating truncated or
  growing tails (the final partial event is dropped, everything complete is
  kept).
- :func:`extract_window` re-emits only the events of a replay window in one
  pass, producing a small, self-contained trace for the classic adapter.
- :func:`attribute_window` computes a diagnostic HOST/DEVICE/SYNC split over
  a stream: per-API-class exclusive unions (launch/sync/graph/memcpy/event/
  alloc/other), kernel and memcpy busy unions, top kernels, and the share of
  runtime calls that are pure device queries (a vLLM-on-Mars signature: 89.2%
  of ~443K calls per rank in the first production window).

Everything here is stdlib-only to honour the package's zero-dependency
contract. Interval unions and percentiles are implemented in pure Python;
inputs are timestamp-ordered vendor streams, so an O(n log n) sort per class
is bounded by the window, not the capture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

WS = " \t\r\n"
Decoder = json.JSONDecoder

API_CLASS_SYNC = "sync"
API_CLASS_GRAPH = "graph"
API_CLASS_LAUNCH = "launch"
API_CLASS_MEMCPY_ASYNC = "memcpy_async"
API_CLASS_EVENT = "event"
API_CLASS_ALLOC = "alloc"
API_CLASS_OTHER = "other"
API_CLASSES = (
    API_CLASS_LAUNCH,
    API_CLASS_GRAPH,
    API_CLASS_SYNC,
    API_CLASS_MEMCPY_ASYNC,
    API_CLASS_EVENT,
    API_CLASS_ALLOC,
    API_CLASS_OTHER,
)
DEVICE_QUERY_TOKENS = ("GetDevice", "PointerGetAttribute", "SetDevice",
                       "CtxGetCurrent", "GetAttribute", "GetProperties")


def api_class(name: str) -> str:
    """Classify a runtime API name into the diagnostic taxonomy."""
    n = name or ""
    if "Synchronize" in n or n.endswith("Query"):
        return API_CLASS_SYNC
    if "Graph" in n or "Capture" in n:
        return API_CLASS_GRAPH
    if "Launch" in n:
        return API_CLASS_LAUNCH
    if "Memcpy" in n or "Memset" in n:
        return API_CLASS_MEMCPY_ASYNC
    if "Event" in n:
        return API_CLASS_EVENT
    if any(t in n for t in ("Malloc", "Free", "MemPool", "HostRegister",
                            "HostUnregister")):
        return API_CLASS_ALLOC
    return API_CLASS_OTHER


def is_device_query(name: str) -> bool:
    """True for runtime calls that only ask the device/driver for state."""
    return any(t in (name or "") for t in DEVICE_QUERY_TOKENS)


def _refill(fh, buf: str, idx: int) -> Tuple[str, int, bool]:
    chunk = fh.read(1 << 24)
    if not chunk:
        return buf, idx, False
    if idx and idx < len(buf):
        buf = buf[idx:] + chunk
    else:
        buf = chunk
    return buf, 0, True


def iter_events(path: Path) -> Iterator[Dict[str, Any]]:
    """Yield complete events from an hcTracer/mcTracer Chrome-trace JSON.

    Memory-frugal: never holds more than a sliding buffer of the file.
    Tolerant of truncated / still-growing tails: the final partial event is
    dropped with a warning on stderr, every complete event is yielded.
    """
    import sys

    dec = Decoder()
    path = Path(path)
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        buf = ""
        started = False
        while True:  # locate the traceEvents array
            chunk = fh.read(1 << 22)
            if not chunk:
                raise ValueError(f"{path}: traceEvents array not found")
            buf += chunk
            k = buf.find('"traceEvents"')
            if k >= 0:
                b = buf.find("[", k + 13)
                if b >= 0:
                    idx = b + 1
                    started = True
                    break
        n = 0
        while True:
            while True:
                while idx < len(buf) and buf[idx] in WS:
                    idx += 1
                if idx < len(buf):
                    break
                buf, idx, ok = _refill(fh, buf, idx)
                if not ok:
                    return
            c = buf[idx]
            if c == "]":
                return
            if c == ",":
                idx += 1
                continue
            while True:
                try:
                    obj, end = dec.raw_decode(buf, idx)
                    break
                except json.JSONDecodeError:
                    buf, idx, ok = _refill(fh, buf, idx)
                    if not ok:
                        print(
                            "hctracer_stream: truncated tail after %d events "
                            "(capture still being written or SIGKILLed?)"
                            % n, file=sys.stderr, flush=True)
                        return
            if isinstance(obj, dict):
                yield obj
                n += 1
            idx = end
            if idx > (1 << 23):
                buf = buf[idx:]
                idx = 0


def extract_window(src: Path, dst: Path, t0_ns: int, t1_ns: int) -> Dict[str, int]:
    """One streaming pass: keep events with t0_ns <= ts < t1_ns (+ metadata).

    hcTracer traces are timestamp-ordered, so the window is a contiguous run,
    but filtering by timestamp (not byte offset) is exact even when the vendor
    interleaves flow/metadata records. Returns scan/keep counts.
    """
    kept: List[Dict[str, Any]] = []
    scanned = 0
    for e in iter_events(src):
        scanned += 1
        ph = e.get("ph")
        ts = e.get("ts")
        if ph == "M":
            kept.append(e)  # metadata is tiny and needed by trace viewers
        elif isinstance(ts, (int, float)) and t0_ns <= int(ts) < t1_ns:
            kept.append(e)
    with Path(dst).open("w", encoding="utf-8") as fh:
        fh.write('{"traceEvents": [')
        first = True
        for e in kept:
            if not first:
                fh.write(", ")
            first = False
            fh.write(json.dumps(e, separators=(",", ":")))
        fh.write("]}")
    return {"scanned": scanned, "kept": len(kept)}


def _merge_cover(intervals: List[Tuple[int, int]]) -> int:
    """Total covered ns of (ts, ts+dur) intervals via sorted merge."""
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    total += cur_e - cur_s
    return total


def _median(vals: List[int]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[len(s) // 2]


def attribute_window(events: Iterable[Dict[str, Any]], window_s: float) -> Dict[str, Any]:
    """Diagnostic HOST/DEVICE/SYNC split over a window's events.

    HOST   = runtime API time on host threads, per class, as exclusive unions
    SYNC   = the sync-class subset (blocking Synchronize/Query calls)
    DEVICE = kernel + memcpy busy unions (merged across streams)
    Also reports the pure-device-query share of API calls (vendor-runtime
    overhead signature) and the heaviest kernels by summed duration.
    """
    api_iv: Dict[str, List[Tuple[int, int]]] = {c: [] for c in API_CLASSES}
    api_cnt: Dict[str, int] = {c: 0 for c in API_CLASSES}
    api_name_cnt: Dict[str, int] = {}
    query_cnt = 0
    query_calls: List[Tuple[int, int]] = []
    kern_iv: List[Tuple[int, int]] = []
    kern_sum: Dict[str, int] = {}
    kern_cnt: Dict[str, int] = {}
    memcpy_iv: List[Tuple[int, int]] = []
    memcpy_bytes = 0
    ts_min: Optional[int] = None
    ts_max: Optional[int] = None

    for e in events:
        if e.get("ph") != "X":
            continue
        ts, dur = e.get("ts"), e.get("dur") or 0
        if not isinstance(ts, (int, float)):
            continue
        ts = int(ts)
        ts_min = ts if ts_min is None else min(ts_min, ts)
        ts_max = ts if ts_max is None else max(ts_max, ts)
        a = e.get("args") or {}
        name = e.get("name") or ""
        pid = e.get("pid")
        if "grid" in a or "dispatch_id" in a or "submit_ts" in a:
            kern_iv.append((ts, ts + int(dur)))
            kern_sum[name] = kern_sum.get(name, 0) + int(dur)
            kern_cnt[name] = kern_cnt.get(name, 0) + 1
        elif "copy_kind" in a or "src_kind" in a:
            memcpy_iv.append((ts, ts + int(dur)))
            memcpy_bytes += int(a.get("bytes") or 0)
        elif pid == 1:
            cls = api_class(name)
            api_iv[cls].append((ts, ts + int(dur)))
            api_cnt[cls] += 1
            api_name_cnt[name] = api_name_cnt.get(name, 0) + 1
            if is_device_query(name):
                query_cnt += 1
                query_calls.append((ts, ts + int(dur)))

    classes: Dict[str, Dict[str, Any]] = {}
    for cls in API_CLASSES:
        iv = api_iv[cls]
        if not iv:
            continue
        classes[cls] = {
            "calls": api_cnt[cls],
            "exclusive_ms": round(_merge_cover(iv) / 1e6, 1),
            "p50_us": round(_median([e - s for s, e in iv]) / 1e3, 1),
        }
    total_api = sum(api_cnt.values())
    sync = classes.get(API_CLASS_SYNC, {})
    top_kernels = sorted(
        ({"name": k, "calls": v, "sum_ms": round(kern_sum[k] / 1e6, 1)}
         for k, v in kern_cnt.items()),
        key=lambda d: -d["sum_ms"])[:16]
    return {
        "window_s": window_s,
        "events_ts_span_s": round((ts_max - ts_min) / 1e9, 3) if ts_min is not None else None,
        "host_api": {
            "calls": total_api,
            "classes": classes,
            "any_api_covered_ms": round(_merge_cover(
                [iv for c in API_CLASSES for iv in api_iv[c]]) / 1e6, 1),
            "any_api_share_of_window_pct": round(
                100.0 * _merge_cover([iv for c in API_CLASSES for iv in api_iv[c]])
                / max(window_s * 1e3, 1e-9), 1),
        },
        "sync": {"calls": sync.get("calls", 0), "exclusive_ms": sync.get("exclusive_ms", 0.0)},
        "device": {
            "kernel_calls": len(kern_iv),
            "kernel_busy_ms": round(_merge_cover(kern_iv) / 1e6, 1),
            "memcpy_calls": len(memcpy_iv),
            "memcpy_bytes": memcpy_bytes,
            "top_kernels": top_kernels,
        },
        "pure_query_api": {
            "calls": query_cnt,
            "share_of_api_calls_pct": round(100.0 * query_cnt / max(total_api, 1), 1),
            "exclusive_ms": round(_merge_cover(query_calls) / 1e6, 1),
        },
    }
