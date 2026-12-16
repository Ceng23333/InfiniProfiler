"""Merge a DLPTI profile with a naive-sidecar host profile (L2 evidence).

Promotion evidence stays dlpti-only: naive sidecar metrics are recorded in
capture provenance and are never appended to ``metrics[]``.

Window overlap contract: both sides expose window bounds via capture
provenance. DLPTI bounds are ``activity_start_ns`` / ``activity_end_ns``
(native export activity timestamps); sidecar bounds are ``window_start_ns`` /
``window_end_ns`` from ``start`` / ``stop`` rows. Missing bounds and low
overlap are warnings, never errors.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .models import ProfileDocument

NAIVE_WARNING_PREFIX = "naive:"


def _number(value: Any) -> Optional[float]:
	if isinstance(value, bool):
		return None
	if isinstance(value, int):
		# Keep ns epoch ints exact: float64 cannot resolve sub-ULP spans.
		return value
	if isinstance(value, float):
		return value
	return None


def _dlpti_bounds(doc: ProfileDocument) -> Tuple[Optional[float], Optional[float]]:
	prov = doc.capture.provenance or {}
	return _number(prov.get("activity_start_ns")), _number(prov.get("activity_end_ns"))


def _sidecar_bounds(doc: ProfileDocument) -> Tuple[Optional[float], Optional[float]]:
	prov = doc.capture.provenance or {}
	return _number(prov.get("window_start_ns")), _number(prov.get("window_end_ns"))


def overlap_fraction(
	dlpti: Tuple[float, float],
	sidecar: Tuple[float, float],
) -> float:
	"""Fraction of the sidecar window covered by the dlpti window."""
	d_start, d_end = dlpti
	s_start, s_end = sidecar
	duration = s_end - s_start
	if duration <= 0:
		return 0.0
	covered = min(d_end, s_end) - max(d_start, s_start)
	return max(0.0, min(1.0, covered / duration))


def naive_metrics_payload(doc: ProfileDocument) -> Dict[str, Dict[str, Any]]:
	metrics: Dict[str, Dict[str, Any]] = {}
	for metric in doc.metrics:
		metrics[metric.name] = {
			"candidate": metric.candidate,
			"baseline": metric.baseline,
			"ratio": metric.ratio,
		}
	return metrics


def merge(
	dlpti_doc: ProfileDocument,
	sidecar_doc: ProfileDocument,
	*,
	min_overlap: float = 0.9,
) -> ProfileDocument:
	"""Merge naive-sidecar host context into a dlpti profile document.

	Returns a new ProfileDocument; inputs are not mutated.
	"""
	warnings: List[str] = list(dlpti_doc.warnings)
	warnings.extend(
		NAIVE_WARNING_PREFIX + item for item in sidecar_doc.warnings
	)
	overlap_warnings: List[str] = []

	d_bounds = _dlpti_bounds(dlpti_doc)
	s_bounds = _sidecar_bounds(sidecar_doc)
	overlap: Optional[float] = None
	if d_bounds[0] is None or d_bounds[1] is None:
		overlap_warnings.append("naive_window_unknown_dlpti_bounds_missing")
	if s_bounds[0] is None or s_bounds[1] is None:
		overlap_warnings.append("naive_window_bounds_missing")
	if None not in d_bounds and None not in s_bounds:
		overlap = overlap_fraction(d_bounds, s_bounds)
		if overlap < min_overlap:
			overlap_warnings.append(
				f"naive_window_not_overlapping_dlpti:{overlap:.4f}"
			)

	sidecar_prov = sidecar_doc.capture.provenance or {}
	naive_sidecar: Dict[str, Any] = {
		"metrics": naive_metrics_payload(sidecar_doc),
		"row_count": sidecar_prov.get("row_count"),
		"window_id": sidecar_prov.get("window_id"),
	}
	if overlap is not None:
		naive_sidecar["window_overlap"] = overlap

	provenance: Dict[str, Any] = dict(dlpti_doc.capture.provenance or {})
	provenance["sources"] = ["dlpti", "naive-sidecar"]
	provenance["naive_sidecar"] = naive_sidecar

	capture = dlpti_doc.capture
	merged = ProfileDocument(
		capture=type(capture)(
			source="dlpti",
			mode=capture.mode,
			pid=capture.pid,
			ranks=list(capture.ranks),
			started_at=capture.started_at,
			ended_at=capture.ended_at,
			provenance=provenance,
		),
		host_signals=list(dlpti_doc.host_signals),
		timing_attribution=dlpti_doc.timing_attribution,
		metrics=list(dlpti_doc.metrics),
		warnings=warnings + overlap_warnings,
	)
	return merged
