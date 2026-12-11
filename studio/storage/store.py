"""Immutable evidence store, read-only replay, and interrupted-session/analysis recovery (D06, D09, WG-D017, A10)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from studio.analysis.pipeline import AnalysisOutput, _verify_committed_analysis_dir, analyze_csv


class EvidenceStore:
    """Filesystem-backed immutable evidence & derivative store."""

    def __init__(self, root_dir: Path) -> None:
        self.root = Path(root_dir)
        self.imports_dir = self.root / "imports"
        self.derivatives_dir = self.root / "derivatives"
        self.reports_dir = self.root / "reports"
        for d in (self.imports_dir, self.derivatives_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

    def import_csv_bytes(
        self,
        source_path: Path,
        *,
        origin: str = "unknown",
        copy_sidecar: bool = True,
    ) -> Dict[str, Any]:
        """Copy raw CSV bytes verbatim into immutable content-addressed storage."""
        src = Path(source_path)
        raw_bytes = src.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        trial_dir = self.imports_dir / digest
        raw_dest = trial_dir / src.name
        meta_index = trial_dir / "import_record.json"

        if meta_index.exists():
            rec = json.loads(meta_index.read_text(encoding="utf-8"))
            rec["deduplicated"] = True
            return rec

        trial_dir.mkdir(parents=True, exist_ok=True)
        raw_dest.write_bytes(raw_bytes)

        copied_sidecar: Optional[str] = None
        if copy_sidecar:
            for ext in (".json", ".serial.txt", ".manifest.json"):
                cand = src.with_suffix(ext)
                if cand.exists():
                    dest_ext = raw_dest.with_suffix(ext)
                    dest_ext.write_bytes(cand.read_bytes())
                    if ext == ".json":
                        copied_sidecar = dest_ext.name

        rec = {
            "trial_id": f"imp-{digest[:12]}",
            "raw_sha256": digest,
            "raw_path": str(raw_dest),
            "original_name": src.name,
            "origin": origin,
            "copied_sidecar": copied_sidecar,
            "deduplicated": False,
        }
        meta_index.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        return rec

    def replay_analyze(
        self,
        source_csv: Path,
        *,
        axis: str = "accel_counts",
        scale_mode: str = "auto",
        fmax_hz: float = 150.0,
        manual_event_s: Optional[float] = None,
        origin_hint: Optional[str] = None,
        route_hint: Optional[str] = None,
        stationary_trial_id: Optional[str] = None,
        inject_write_failure: bool = False,
    ) -> AnalysisOutput:
        """Analyze a CSV (even on read-only media) writing immutable committed derivatives into this store (D09, WG-D017)."""
        return analyze_csv(
            source_csv,
            axis=axis,
            scale_mode=scale_mode,
            fmax_hz=fmax_hz,
            manual_event_s=manual_event_s,
            output_dir=self.derivatives_dir,
            write_outputs=True,
            origin_hint=origin_hint,
            route_hint=route_hint,
            stationary_trial_id=stationary_trial_id,
            inject_write_failure=inject_write_failure,
        )

    def list_analyses_for_digest(self, raw_sha256: str) -> List[Path]:
        """Return ONLY verified committed analysis detail JSONs for a full 64-char raw SHA-256 (WG-D017)."""
        bucket = self.derivatives_dir / raw_sha256
        if not bucket.exists():
            return []
        committed: List[Path] = []
        for p in sorted(bucket.iterdir()):
            if not p.is_dir() or p.name.startswith("."):
                continue
            if _verify_committed_analysis_dir(p, raw_sha256, p.name):
                committed.append(p / "analysis_detail.json")
        return committed

    def recover_interrupted_analyses(self) -> List[Dict[str, Any]]:
        """Scan derivatives store for uncommitted staging or interrupted analysis directories (WG-D017)."""
        found: List[Dict[str, Any]] = []
        if not self.derivatives_dir.exists():
            return found
        for raw_bucket in sorted(self.derivatives_dir.iterdir()):
            if not raw_bucket.is_dir():
                continue
            raw_sha = raw_bucket.name
            for entry in sorted(raw_bucket.iterdir()):
                if not entry.is_dir():
                    continue
                if entry.name.startswith(".stage_") or entry.name.startswith(".interrupted_"):
                    found.append({"path": str(entry), "state": "interrupted", "kind": "analysis_staging"})
                elif not _verify_committed_analysis_dir(entry, raw_sha, entry.name):
                    found.append({"path": str(entry), "state": "interrupted", "kind": "uncommitted_analysis"})
        return found

    @staticmethod
    def recover_interrupted_sessions(capture_dir: Path) -> List[Dict[str, Any]]:
        """Scan a capture directory on startup and mark uncommitted staging/partial bundles as interrupted (D06)."""
        capture_dir = Path(capture_dir)
        if not capture_dir.exists():
            return []
        interrupted: List[Dict[str, Any]] = []

        for entry in sorted(capture_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith(".staging_"):
                marker = entry / "INTERRUPTED.json"
                if not marker.exists():
                    marker.write_text(
                        json.dumps({"state": "interrupted", "reason": "uncommitted staging directory"}, indent=2),
                        encoding="utf-8",
                    )
                interrupted.append({"path": str(entry), "state": "interrupted", "kind": "staging_dir"})

        for partial in sorted(capture_dir.glob("*.partial")):
            manifest = partial.with_suffix(".manifest.json")
            if not manifest.exists():
                interrupted.append({"path": str(partial), "state": "interrupted", "kind": "partial_capture"})

        for mf in sorted(capture_dir.glob("*.manifest.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("committed") is not True:
                    interrupted.append({"path": str(mf), "state": "interrupted", "kind": "uncommitted_manifest"})
            except (OSError, ValueError):
                interrupted.append({"path": str(mf), "state": "interrupted", "kind": "corrupt_manifest"})

        return interrupted
