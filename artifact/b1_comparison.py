"""Load the verified Round 6 comparison without rewriting the historical logs.

The original A100 log and the retained G4 rows predate per-tensor fingerprints.
Their original model IDs are checked, but they do not acquire replay provenance.
The 150 shared replay rows plus the 5 symmetric disjoint-8K B=32 backfill rows
(155 unique verified RTX PRO 6000 cells total, superseding the earlier 1-cell
disjoint replay and the 4 un-fingerprinted historical disjoint-8K B=32 rows)
carry verified revision, adapter SHA-256 digests, and 3-trial traces.
"""

from pathlib import Path

if __package__:
    from . import judge_b1 as audit
else:
    import judge_b1 as audit


A100_SHA256 = "82ba8f6956b5e889f5df427fc0b69eec04bcece0b2810223116a01014d72611e"


def b1_sources(r6: Path, gpu: str) -> list[Path]:
    """Return L1 sources in order: historical, shared, disjoint_1cell, disjoint_8k_sym, L4 gate."""
    if gpu not in ("a100", "g4"):
        raise ValueError(f"Unexpected B1 GPU {gpu!r}")
    paths = [r6 / gpu / "b1_h2h" / audit.RECORDS]
    if gpu == "g4":
        replay = r6 / gpu / "b1_replay"
        sym_disjoint = r6 / "symmetry_backfill" / "g4" / "g4_b1_disjoint_8k" / audit.RECORDS
        paths += [
            replay / "shared" / audit.RECORDS,
            replay / "disjoint" / audit.RECORDS,
            sym_disjoint,
            r6 / "l4" / "b1_replay" / audit.RECORDS,
        ]
    return paths


def load_b1(r6: Path, gpu: str) -> list[dict]:
    """Fail on an incomplete replay. Preserve historical repeats for downstream deduplication."""
    original, *replacement = b1_sources(r6, gpu)
    if gpu == "a100":
        if audit.digest(original.read_bytes()) != A100_SHA256:
            raise ValueError("Historical A100 B1 log changed")
        rows = audit.read_rows(original)
        if len(rows) != 246 or any(r["model"] != audit.MODEL for r in rows):
            raise ValueError("A100 B1 checkpoint or row-count mismatch")
        return rows

    shared, disjoint_1, sym_disjoint, gate = replacement
    keep = audit.check_legacy(original)
    audit.judge([shared.parent, disjoint_1.parent], "full", l4_dir=gate.parent)
    audit.judge([shared.parent, sym_disjoint.parent], "full_symmetric", l4_dir=gate.parent)
    verified_keys = set()
    for source, expected in ((shared, audit.SHARED), (sym_disjoint, audit.DISJOINT_8K)):
        rows = audit.read_rows(source)
        keys = {tuple(r[k] for k in audit.KEY) for r in rows}
        if len(rows) != len(expected) or keys != expected:
            raise ValueError(f"Wrong B1 replacement matrix in {source}")
        verified_keys |= keys
        keep.extend(rows)
    if (
        len(verified_keys) != 155
        or len(keep) != 229
        or len({tuple(r[k] for k in audit.KEY) for r in keep}) != 215
    ):
        raise ValueError("Incomplete combined RTX PRO 6000 B1 matrix")
    return keep
