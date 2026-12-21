"""Core canary needle depth injection and U-curve recall diagnostics."""
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ProberError(ValueError):
    """Raised when haystack, canary needles, or probe responses are invalid."""


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s-]", " ", text.lower())).strip()


@dataclass(frozen=True)
class CanaryNeedle:
    """Verifiable canary fact and expected answer key."""

    needle_id: str
    fact_text: str
    answer_key: str

    def __post_init__(self) -> None:
        if not self.needle_id or not self.needle_id.strip():
            raise ProberError("needle_id must be non-empty")
        if not self.fact_text or not self.fact_text.strip():
            raise ProberError(f"fact_text must be non-empty for {self.needle_id}")
        if not self.answer_key or not self.answer_key.strip():
            raise ProberError(f"answer_key must be non-empty for {self.needle_id}")


@dataclass(frozen=True)
class ProbePlacement:
    """Single generated probe context with canary injected at target depth."""

    probe_id: str
    needle_id: str
    target_depth_pct: float
    actual_depth_pct: float
    answer_key: str
    context_text: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "needle_id": self.needle_id,
            "target_depth_pct": round(self.target_depth_pct, 2),
            "actual_depth_pct": round(self.actual_depth_pct, 2),
            "answer_key": self.answer_key,
            "context_chars": len(self.context_text),
        }


@dataclass(frozen=True)
class DepthBucketStats:
    """Aggregated recall metrics for a depth band (early, middle, late)."""

    bucket_name: str
    probe_count: int
    exact_hits: int
    mean_token_recall: float
    accuracy: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bucket_name": self.bucket_name,
            "probe_count": self.probe_count,
            "exact_hits": self.exact_hits,
            "mean_token_recall": round(self.mean_token_recall, 4),
            "accuracy": round(self.accuracy, 4),
        }


@dataclass(frozen=True)
class LayoutProbeReport:
    """Full U-curve sensitivity diagnostic report."""

    total_probes: int
    overall_recall: float
    edge_accuracy: float
    middle_accuracy: float
    u_curve_dip: float
    middle_vulnerability_flag: bool
    bucket_stats: Tuple[DepthBucketStats, ...]
    per_probe_scores: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_probes": self.total_probes,
            "overall_recall": round(self.overall_recall, 4),
            "edge_accuracy": round(self.edge_accuracy, 4),
            "middle_accuracy": round(self.middle_accuracy, 4),
            "u_curve_dip": round(self.u_curve_dip, 4),
            "middle_vulnerability_flag": self.middle_vulnerability_flag,
            "bucket_stats": [b.to_dict() for b in self.bucket_stats],
            "per_probe_scores": {k: round(v, 4) for k, v in self.per_probe_scores.items()},
        }


def generate_probe_suite(
    haystack_text: str,
    needles: Sequence[CanaryNeedle],
    depth_percentiles: Sequence[float] = (0.0, 25.0, 50.0, 75.0, 100.0),
) -> Tuple[ProbePlacement, ...]:
    """Injects each canary needle at every target depth percentile along sentence boundaries."""
    if not haystack_text or not haystack_text.strip():
        raise ProberError("haystack_text must be non-empty")
    if not needles:
        raise ProberError("needles must not be empty")
    if not depth_percentiles:
        raise ProberError("depth_percentiles must not be empty")

    sentences = _split_sentences(haystack_text)
    if not sentences:
        raise ProberError("haystack_text produced no sentences")

    placements: List[ProbePlacement] = []
    n_sents = len(sentences)
    for needle in needles:
        for pct in depth_percentiles:
            if not (0.0 <= pct <= 100.0):
                raise ProberError(f"depth percentile must be in [0, 100], got {pct}")
            insert_idx = int(round((pct / 100.0) * n_sents))
            insert_idx = max(0, min(n_sents, insert_idx))
            combined = sentences[:insert_idx] + [needle.fact_text] + sentences[insert_idx:]
            actual_pct = (insert_idx / float(max(1, n_sents))) * 100.0
            probe_id = f"{needle.needle_id}@p{int(round(pct))}"
            placements.append(
                ProbePlacement(
                    probe_id=probe_id,
                    needle_id=needle.needle_id,
                    target_depth_pct=float(pct),
                    actual_depth_pct=actual_pct,
                    answer_key=needle.answer_key,
                    context_text=" ".join(combined),
                )
            )
    return tuple(placements)


def _bucket_for_depth(pct: float) -> str:
    if pct < 25.0:
        return "early_0_25"
    if pct <= 75.0:
        return "middle_25_75"
    return "late_75_100"


def _score_answer(expected: str, actual: str) -> Tuple[bool, float]:
    norm_exp = _normalize(expected)
    norm_act = _normalize(actual)
    if not norm_exp:
        return False, 0.0
    if norm_exp in norm_act:
        return True, 1.0
    exp_tokens = set(norm_exp.split())
    act_tokens = set(norm_act.split())
    if not exp_tokens:
        return False, 0.0
    recall = len(exp_tokens & act_tokens) / float(len(exp_tokens))
    return recall >= 0.999, recall


def evaluate_probe_responses(
    placements: Sequence[ProbePlacement],
    responses_by_probe_id: Dict[str, str],
    dip_alert_threshold: float = 0.20,
) -> LayoutProbeReport:
    """Scores probe responses across depth buckets and computes U-curve dip."""
    if not placements:
        raise ProberError("placements must not be empty")
    if dip_alert_threshold < 0.0:
        raise ProberError("dip_alert_threshold must be >= 0")

    bucket_items: Dict[str, List[Tuple[bool, float]]] = defaultdict(list)
    per_probe: Dict[str, float] = {}
    all_recalls: List[float] = []

    for pl in placements:
        resp = responses_by_probe_id.get(pl.probe_id, "")
        exact, recall = _score_answer(pl.answer_key, resp)
        per_probe[pl.probe_id] = recall
        all_recalls.append(recall)
        bucket_items[_bucket_for_depth(pl.target_depth_pct)].append((exact, recall))

    bucket_order = ("early_0_25", "middle_25_75", "late_75_100")
    stats: List[DepthBucketStats] = []
    acc_by_bucket: Dict[str, float] = {}

    for bname in bucket_order:
        entries = bucket_items.get(bname, [])
        if not entries:
            continue
        exact_hits = sum(1 for ex, _ in entries if ex)
        mean_rec = sum(rec for _, rec in entries) / float(len(entries))
        acc = exact_hits / float(len(entries))
        acc_by_bucket[bname] = acc
        stats.append(
            DepthBucketStats(
                bucket_name=bname,
                probe_count=len(entries),
                exact_hits=exact_hits,
                mean_token_recall=mean_rec,
                accuracy=acc,
            )
        )

    edge_vals = [acc_by_bucket[b] for b in ("early_0_25", "late_75_100") if b in acc_by_bucket]
    edge_acc = sum(edge_vals) / float(len(edge_vals)) if edge_vals else (sum(all_recalls) / float(len(all_recalls)))
    mid_acc = acc_by_bucket.get("middle_25_75", edge_acc)
    dip = edge_acc - mid_acc
    overall = sum(all_recalls) / float(len(all_recalls))

    return LayoutProbeReport(
        total_probes=len(placements),
        overall_recall=overall,
        edge_accuracy=edge_acc,
        middle_accuracy=mid_acc,
        u_curve_dip=dip,
        middle_vulnerability_flag=dip >= dip_alert_threshold,
        bucket_stats=tuple(stats),
        per_probe_scores=per_probe,
    )
