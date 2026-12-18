"""Phase 2 (Gate-2) C2 four-way decider, hard policy gate, and Spider-CU harness."""

from .gate import (
    C2Decision,
    C2Outcome,
    EvidenceLabel,
    RepairFn,
    RepairResponse,
    c2_decide_and_enforce,
    try_fold_where_projection,
)

__all__ = [
    "C2Decision",
    "C2Outcome",
    "EvidenceLabel",
    "RepairFn",
    "RepairResponse",
    "c2_decide_and_enforce",
    "try_fold_where_projection",
]
