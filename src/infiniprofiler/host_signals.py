"""Emit the Orchestrator host-signals payload from a merged profile.

Top-level keys are exactly: ``source``, ``parser``, ``host_signals``,
``compare``, ``note``. DLPTI families/buckets map 1:1 by name; naive-sidecar
metrics come from ``provenance.naive_sidecar`` and are flagged as L2 host
context, never promotion evidence.

Parity rule (Orchestrator kit wording): when only one role exists (no
baseline) the ratio is 1.0 and the note reads "single-role absolute totals;
dual merge fills InfiniLM/vLLM ratio".
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .models import ProfileDocument

PARSER_NAME = "dlpti+naive_host_signals"
SINGLE_ROLE_NOTE = "single-role absolute totals; dual merge fills InfiniLM/vLLM ratio"
NAIVE_NOTE = "L2 host context; not promotion evidence"


def _signal(
	name: str,
	candidate: Optional[float],
	baseline: Optional[float],
	ratio: Optional[float],
	source: str,
	note: str,
) -> Dict[str, Any]:
	if baseline is None:
		ratio = 1.0
		note = f"{note}; {SINGLE_ROLE_NOTE}"
	return {
		"name": name,
		"candidate": candidate,
		"baseline": baseline,
		"ratio": ratio,
		"source": source,
		"note": note,
	}


def emit(profile: ProfileDocument) -> Dict[str, Any]:
	"""Build the host-signals payload from a (merged) profile document."""
	signals: List[Dict[str, Any]] = []
	for host in profile.host_signals:
		signals.append(
			_signal(
				name=host.family,
				candidate=host.candidate,
				baseline=host.baseline,
				ratio=host.ratio,
				source=host.source,
				note="dlpti host family total_us",
			)
		)
	for metric in profile.metrics:
		signals.append(
			_signal(
				name=metric.name,
				candidate=metric.candidate,
				baseline=metric.baseline,
				ratio=metric.ratio,
				source=metric.source,
				note="dlpti cu-bucket metric (promotion evidence)",
			)
		)
	naive = (profile.capture.provenance or {}).get("naive_sidecar") or {}
	for name, item in sorted((naive.get("metrics") or {}).items()):
		signals.append(
			_signal(
				name=name,
				candidate=item.get("candidate"),
				baseline=item.get("baseline"),
				ratio=item.get("ratio"),
				source="naive-sidecar",
				note=NAIVE_NOTE,
			)
		)
	return {
		"source": profile.capture.source,
		"parser": PARSER_NAME,
		"host_signals": signals,
		"compare": {},
		"note": (
			"promotion evidence is dlpti-only; naive-sidecar signals are L2 "
			"host context and must not gate ranking"
		),
	}
