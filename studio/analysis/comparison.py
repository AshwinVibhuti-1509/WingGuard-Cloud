"""Repeatability statistics and controlled-condition comparison (D05, D12, WG-D015, WG-D016, Residual WG-D017, A08, A09).

Residual WG-D017 guarantees:
- Verifies SHA-256 digests of ALL committed comparison files (`condition_summary.txt`,
  `condition_comparison.json`, `condition_comparison.png`) before idempotent reuse.
- Raises RuntimeError if a committed comparison directory has tampered or missing files.
- Raises FileExistsError (NEVER swallowed by OSError) if a different comparison_identity
  targets an already-committed output directory.
- Uses exclusive directory lockfile during publication so concurrent writers never collide.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studio import SCHEMA_VERSION, SOFTWARE_LABEL
from studio.analysis.pipeline import AnalysisOutput
from studio.analysis.stationary import StationaryScreenResult

REQUIRED_COMPARISON_FILES = (
    "condition_summary.txt",
    "condition_comparison.json",
    "condition_comparison.png",
)


@dataclass
class GroupSummary:
    condition: str
    attempted_count: int
    eligible_count: int
    included_trial_ids: List[str]
    excluded: List[Dict[str, Any]]
    mean_hz: Optional[float]
    sample_sd_hz: Optional[float]
    cv_percent: Optional[float]
    setup_ids: List[str]
    setup_revisions: List[str] = field(default_factory=list)
    axes: List[str] = field(default_factory=list)
    sensor_configs: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition": self.condition,
            "attempted_count": self.attempted_count,
            "eligible_count": self.eligible_count,
            "included_trial_ids": self.included_trial_ids,
            "excluded": self.excluded,
            "mean_hz": self.mean_hz,
            "sample_sd_hz": self.sample_sd_hz,
            "cv_percent": self.cv_percent,
            "setup_ids": self.setup_ids,
            "setup_revisions": self.setup_revisions,
            "axes": self.axes,
            "sensor_configs": self.sensor_configs,
            "reasons": self.reasons,
        }


@dataclass
class ComparisonResult:
    eligible: bool
    setup_id: Optional[str]
    setup_revision: Optional[str]
    mode_label: Optional[str]
    peak_identity_reviewed: bool
    stationary_screen_qualified: bool
    stationary_capture_id: Optional[str]
    baseline_group: GroupSummary
    modified_group: GroupSummary
    signed_diff_hz: Optional[float]
    percent_shift: Optional[float]
    comparison_identity: Optional[str] = None
    reasons: List[str] = field(default_factory=list)
    output_files: Dict[str, str] = field(default_factory=dict)
    replayed_from_committed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eligible": self.eligible,
            "setup_id": self.setup_id,
            "setup_revision": self.setup_revision,
            "mode_label": self.mode_label,
            "peak_identity_reviewed": self.peak_identity_reviewed,
            "stationary_screen_qualified": self.stationary_screen_qualified,
            "stationary_capture_id": self.stationary_capture_id,
            "baseline_group": self.baseline_group.to_dict(),
            "modified_group": self.modified_group.to_dict(),
            "signed_diff_hz": self.signed_diff_hz,
            "percent_shift": self.percent_shift,
            "comparison_identity": self.comparison_identity,
            "reasons": self.reasons,
            "output_files": self.output_files,
            "replayed_from_committed": self.replayed_from_committed,
        }


def compute_repeatability_stats(values: Sequence[float]) -> Tuple[float, float, float]:
    """Compute mean, sample SD (ddof=1), and CV (%) for >= 2 positive values (A08)."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("Need at least 2 finite values for repeatability statistics")
    mean_val = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=1))
    if mean_val <= 0:
        raise ValueError("Mean frequency must be positive for CV calculation")
    cv_pct = float(100.0 * sd_val / mean_val)
    return mean_val, sd_val, cv_pct


def evaluate_group(
    analyses: Sequence[AnalysisOutput],
    *,
    expected_condition: str,
    expected_setup_id: Optional[str] = None,
    expected_setup_revision: Optional[str] = None,
    expected_mode_label: Optional[str] = None,
    expected_stationary_id: Optional[str] = None,
    expected_axis: Optional[str] = None,
    expected_configuration: Optional[str] = None,
    require_stationary_link: bool = False,
    require_mode_label: bool = False,
    min_trials: int = 5,
    seen_capture_ids: Optional[set[str]] = None,
    seen_hashes: Optional[set[str]] = None,
    seen_parents: Optional[set[str]] = None,
) -> Tuple[GroupSummary, List[AnalysisOutput]]:
    """Select eligible independent trials for one condition and record every exclusion reason."""
    cids = seen_capture_ids if seen_capture_ids is not None else set()
    hashes = seen_hashes if seen_hashes is not None else set()
    parents = seen_parents if seen_parents is not None else set()

    included: List[AnalysisOutput] = []
    excluded: List[Dict[str, Any]] = []
    setup_ids_seen: List[str] = []
    setup_revs_seen: List[str] = []
    axes_seen: List[str] = []
    configs_seen: List[str] = []

    for an in analyses:
        tr = an.trial_record
        ar = an.analysis_record
        tid = tr["trial_id"]
        meta = an.detail.get("provenance", {}).get("metadata") or {}
        excl_reasons: List[str] = []

        if ar["eligibility"] != "qualified" or ar["qualified_fd_hz"] is None:
            excl_reasons.append("NOT_QUALIFIED:" + ",".join(ar["reasons"][:3]))
        if tr["origin"] != "team_measured":
            excl_reasons.append(f"ORIGIN_{tr['origin'].upper()}")
        if tr["integrity"] != "verified_bundle":
            excl_reasons.append(f"INTEGRITY_{tr['integrity'].upper()}")
        if tr["kind"] != "tap":
            excl_reasons.append(f"KIND_{tr['kind'].upper()}")

        sid = tr["setup_id"]
        if not sid or not str(sid).strip():
            excl_reasons.append("MISSING_SETUP_ID")
        elif expected_setup_id and sid != expected_setup_id:
            excl_reasons.append(f"SETUP_ID_MISMATCH:{sid}!={expected_setup_id}")

        srev = meta.get("setup_revision")
        if not srev or not isinstance(srev, str) or not srev.strip():
            excl_reasons.append("MISSING_SETUP_REVISION")
        elif expected_setup_revision and srev != expected_setup_revision:
            excl_reasons.append(f"SETUP_REVISION_MISMATCH:{srev}!={expected_setup_revision}")

        cond = tr["condition_id"]
        if not cond or cond != expected_condition:
            excl_reasons.append(f"CONDITION_MISMATCH:{cond}!={expected_condition}")

        trial_stat = tr.get("stationary_trial_id")
        if require_stationary_link:
            if not trial_stat or not str(trial_stat).strip():
                excl_reasons.append("MISSING_STATIONARY_TRIAL_ID")
            elif expected_stationary_id and trial_stat != expected_stationary_id:
                excl_reasons.append(f"STATIONARY_TRIAL_MISMATCH:{trial_stat}!={expected_stationary_id}")

        t_mode = meta.get("mode_label")
        if require_mode_label or expected_mode_label is not None:
            if not t_mode or not isinstance(t_mode, str) or not t_mode.strip():
                excl_reasons.append("MISSING_MODE_LABEL")
            elif expected_mode_label is not None and t_mode != expected_mode_label:
                excl_reasons.append(f"MODE_LABEL_MISMATCH:{t_mode}!={expected_mode_label}")

        t_axis = ar["parameters"]["axis"]
        if expected_axis and t_axis != expected_axis:
            excl_reasons.append(f"RESPONSE_AXIS_MISMATCH:{t_axis}!={expected_axis}")
        t_cfg = meta.get("configuration")
        if not t_cfg or not isinstance(t_cfg, str) or not t_cfg.strip():
            excl_reasons.append("MISSING_SENSOR_CONFIGURATION")
        elif expected_configuration and t_cfg != expected_configuration:
            excl_reasons.append("SENSOR_CONFIGURATION_MISMATCH")

        cid = tr["capture_id"]
        raw_h = tr["raw_sha256"]
        parent = tr["parent_trial_id"] or tid

        if not cid:
            excl_reasons.append("MISSING_CAPTURE_ID")
        elif cid in cids:
            excl_reasons.append("DUPLICATE_CAPTURE_ID")
        if raw_h in hashes:
            excl_reasons.append("DUPLICATE_RAW_SHA256")
        if parent in parents:
            excl_reasons.append("SHARED_PARENT_TRIAL")

        if excl_reasons:
            excluded.append({"trial_id": tid, "raw_sha256": raw_h, "reasons": excl_reasons})
            continue

        cids.add(cid)  # type: ignore[arg-type]
        hashes.add(raw_h)
        parents.add(parent)
        if sid and sid not in setup_ids_seen:
            setup_ids_seen.append(sid)
        if srev and srev not in setup_revs_seen:
            setup_revs_seen.append(srev)
        if t_axis not in axes_seen:
            axes_seen.append(t_axis)
        if t_cfg and t_cfg not in configs_seen:
            configs_seen.append(t_cfg)
        included.append(an)

    group_reasons: List[str] = []
    if len(setup_ids_seen) > 1:
        group_reasons.append("MIXED_SETUP_IDS:" + ",".join(setup_ids_seen))
    if len(setup_revs_seen) > 1:
        group_reasons.append("MIXED_SETUP_REVISIONS:" + ",".join(setup_revs_seen))
    if len(axes_seen) > 1:
        group_reasons.append("MIXED_RESPONSE_AXES:" + ",".join(axes_seen))
    if len(configs_seen) > 1:
        group_reasons.append("MIXED_SENSOR_CONFIGURATIONS")
    if len(included) < min_trials:
        group_reasons.append(f"INSUFFICIENT_ELIGIBLE_TRIALS:{len(included)}<{min_trials}")

    mean_hz = sd_hz = cv_pct = None
    if len(included) >= min_trials and len(setup_ids_seen) == 1 and len(setup_revs_seen) == 1:
        vals = [float(x.analysis_record["qualified_fd_hz"]) for x in included]
        mean_hz, sd_hz, cv_pct = compute_repeatability_stats(vals)

    summary = GroupSummary(
        condition=expected_condition,
        attempted_count=len(analyses),
        eligible_count=len(included),
        included_trial_ids=[x.trial_record["trial_id"] for x in included],
        excluded=excluded,
        mean_hz=mean_hz,
        sample_sd_hz=sd_hz,
        cv_percent=cv_pct,
        setup_ids=setup_ids_seen,
        setup_revisions=setup_revs_seen,
        axes=axes_seen,
        sensor_configs=configs_seen,
        reasons=group_reasons,
    )
    return summary, included


def _boxplot_compat(ax: Any, data: Sequence[Any], tick_names: Sequence[str]) -> Any:
    """Matplotlib 3.8 through 3.11+ compatible boxplot labeling (WG-D016)."""
    try:
        return ax.boxplot(data, tick_labels=list(tick_names))
    except TypeError as exc:
        if "tick_labels" in str(exc):
            return ax.boxplot(data, labels=list(tick_names))
        raise


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _acquire_lock(lock_path: Path, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}".encode("ascii"))
            os.close(fd)
            return
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for comparison publication lock: {lock_path}")
            time.sleep(0.02)


def _release_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except OSError:
        pass


def verify_committed_comparison_dir(out_path: Path, expected_identity: str) -> Tuple[bool, str]:
    """Verify commit manifest and ALL committed comparison file SHA-256 digests (Residual WG-D017)."""
    commit_path = out_path / "comparison_commit.json"
    if not commit_path.exists():
        return False, "COMMIT_MANIFEST_MISSING"
    try:
        commit = json.loads(commit_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"COMMIT_MANIFEST_CORRUPT:{exc}"
    if not isinstance(commit, dict) or commit.get("committed") is not True:
        return False, "COMMIT_MANIFEST_UNCOMMITTED"
    if commit.get("comparison_identity") != expected_identity:
        return False, "IDENTITY_CONFLICT"
    files = commit.get("files")
    if not isinstance(files, dict):
        return False, "COMMIT_FILES_MAP_INVALID"
    for fname in REQUIRED_COMPARISON_FILES:
        if fname not in files:
            return False, f"COMMIT_MISSING_ENTRY:{fname}"
        fp = out_path / fname
        if not fp.exists():
            return False, f"COMMITTED_FILE_MISSING:{fname}"
        if _sha256_file(fp) != files[fname]:
            return False, f"COMMITTED_FILE_TAMPERED:{fname}"
    return True, "OK"


def compare_condition_groups(
    baseline_analyses: Sequence[AnalysisOutput],
    modified_analyses: Sequence[AnalysisOutput],
    *,
    baseline_condition: str = "healthy",
    modified_condition: str = "modified",
    stationary_screen: Optional[StationaryScreenResult] = None,
    mode_label: Optional[str] = None,
    peak_identity_reviewed: bool = False,
    min_trials: int = 5,
    output_dir: Optional[Path] = None,
    identity_subdir: bool = False,
) -> ComparisonResult:
    """Compare two controlled conditions of the same setup with strict scientific & immutability gates."""
    top_reasons: List[str] = []

    if not baseline_condition or not str(baseline_condition).strip() or not modified_condition or not str(modified_condition).strip():
        top_reasons.append("EXPLICIT_CONDITION_DEFINITIONS_REQUIRED")
    elif baseline_condition == modified_condition:
        top_reasons.append("CONDITIONS_MUST_BE_DISTINCT")

    clean_mode = mode_label.strip() if isinstance(mode_label, str) else ""
    if not clean_mode:
        top_reasons.append("COMMON_MODE_LABEL_REQUIRED")
    if not peak_identity_reviewed:
        top_reasons.append("PEAK_IDENTITY_REVIEW_REQUIRED")

    stat_ok = bool(
        stationary_screen is not None
        and stationary_screen.qualified
        and stationary_screen.setup_id
        and stationary_screen.setup_revision
        and stationary_screen.capture_id
    )
    if not stat_ok:
        top_reasons.append("QUALIFIED_STATIONARY_SCREEN_REQUIRED")

    exp_setup = stationary_screen.setup_id if stat_ok and stationary_screen else None
    exp_rev = stationary_screen.setup_revision if stat_ok and stationary_screen else None
    exp_stat_id = stationary_screen.capture_id if stat_ok and stationary_screen else None
    exp_cfg = stationary_screen.configuration if stat_ok and stationary_screen else None

    shared_cids: set[str] = set()
    shared_hashes: set[str] = set()
    shared_parents: set[str] = set()

    base_summary, base_inc = evaluate_group(
        baseline_analyses,
        expected_condition=baseline_condition,
        expected_setup_id=exp_setup,
        expected_setup_revision=exp_rev,
        expected_mode_label=clean_mode or None,
        expected_stationary_id=exp_stat_id,
        expected_configuration=exp_cfg,
        require_stationary_link=True,
        require_mode_label=True,
        min_trials=min_trials,
        seen_capture_ids=shared_cids,
        seen_hashes=shared_hashes,
        seen_parents=shared_parents,
    )
    mod_summary, mod_inc = evaluate_group(
        modified_analyses,
        expected_condition=modified_condition,
        expected_setup_id=exp_setup,
        expected_setup_revision=exp_rev,
        expected_mode_label=clean_mode or None,
        expected_stationary_id=exp_stat_id,
        expected_configuration=exp_cfg,
        require_stationary_link=True,
        require_mode_label=True,
        min_trials=min_trials,
        seen_capture_ids=shared_cids,
        seen_hashes=shared_hashes,
        seen_parents=shared_parents,
    )

    reasons: List[str] = list(top_reasons)
    reasons.extend(f"BASELINE:{r}" for r in base_summary.reasons)
    reasons.extend(f"MODIFIED:{r}" for r in mod_summary.reasons)

    all_setups = sorted(set(base_summary.setup_ids + mod_summary.setup_ids))
    all_revs = sorted(set(base_summary.setup_revisions + mod_summary.setup_revisions))
    all_axes = sorted(set(base_summary.axes + mod_summary.axes))
    all_cfgs = sorted(set(base_summary.sensor_configs + mod_summary.sensor_configs))

    setup_id = all_setups[0] if len(all_setups) == 1 else None
    setup_rev = all_revs[0] if len(all_revs) == 1 else None
    if len(all_setups) == 0:
        reasons.append("NO_VALID_SETUP_ID")
    elif len(all_setups) > 1:
        reasons.append("MIXED_SETUPS_ACROSS_CONDITIONS:" + ",".join(all_setups))
    if len(all_revs) == 0:
        reasons.append("NO_VALID_SETUP_REVISION")
    elif len(all_revs) > 1:
        reasons.append("MIXED_SETUP_REVISIONS_ACROSS_CONDITIONS:" + ",".join(all_revs))
    if len(all_axes) > 1:
        reasons.append("MIXED_RESPONSE_AXES_ACROSS_CONDITIONS:" + ",".join(all_axes))
    if len(all_cfgs) > 1:
        reasons.append("MIXED_SENSOR_CONFIGS_ACROSS_CONDITIONS")

    eligible = (
        not reasons
        and base_summary.mean_hz is not None
        and mod_summary.mean_hz is not None
        and base_summary.mean_hz > 0
    )

    signed_diff: Optional[float] = None
    pct_shift: Optional[float] = None
    if eligible and base_summary.mean_hz is not None and mod_summary.mean_hz is not None:
        signed_diff = float(mod_summary.mean_hz - base_summary.mean_hz)
        pct_shift = float(100.0 * signed_diff / base_summary.mean_hz)

    cmp_identity = hashlib.sha256(
        json.dumps(
            {
                "software": SOFTWARE_LABEL,
                "schema_version": SCHEMA_VERSION,
                "setup_id": setup_id,
                "setup_revision": setup_rev,
                "stationary_capture_id": exp_stat_id,
                "mode_label": clean_mode or None,
                "baseline_condition": baseline_condition,
                "modified_condition": modified_condition,
                "baseline_ids": [x.parameter_hash for x in base_inc],
                "modified_ids": [x.parameter_hash for x in mod_inc],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    result = ComparisonResult(
        eligible=eligible,
        setup_id=setup_id,
        setup_revision=setup_rev,
        mode_label=clean_mode or None,
        peak_identity_reviewed=peak_identity_reviewed,
        stationary_screen_qualified=stat_ok,
        stationary_capture_id=exp_stat_id,
        baseline_group=base_summary,
        modified_group=mod_summary,
        signed_diff_hz=signed_diff,
        percent_shift=pct_shift,
        comparison_identity=cmp_identity,
        reasons=list(dict.fromkeys(reasons)),
    )

    if output_dir is not None and eligible:
        base_out = Path(output_dir)
        out_path = (base_out / cmp_identity) if identity_subdir else base_out
        out_path.mkdir(parents=True, exist_ok=True)
        lock_path = out_path / ".lock_comparison"

        _acquire_lock(lock_path)
        try:
            commit_path = out_path / "comparison_commit.json"
            if commit_path.exists():
                ok, status_code = verify_committed_comparison_dir(out_path, cmp_identity)
                if ok:
                    result.output_files = {
                        fname: str(out_path / fname) for fname in REQUIRED_COMPARISON_FILES
                    }
                    result.replayed_from_committed = True
                    return result
                if status_code == "IDENTITY_CONFLICT":
                    # Residual WG-D017: NEVER swallow FileExistsError inside an OSError handler!
                    raise FileExistsError(
                        f"Committed comparison output already exists in '{out_path}' with a different identity; "
                        "refusing to overwrite immutable published results."
                    )
                raise RuntimeError(
                    f"Existing committed comparison directory '{out_path}' failed integrity verification ({status_code}); "
                    "refusing reuse or silent overwrite."
                )

            stage_dir = Path(tempfile.mkdtemp(prefix=".stage_cmp_", dir=out_path))
            try:
                summary_txt = (
                    f"Setup ID: {setup_id} (revision: {setup_rev})\n"
                    f"Stationary rest screen: {exp_stat_id}\n"
                    f"Mode label: {clean_mode} (operator reviewed)\n"
                    f"{baseline_condition.capitalize()} n={base_summary.eligible_count}: "
                    f"{base_summary.mean_hz:.3f} Hz, SD {base_summary.sample_sd_hz:.3f} Hz, CV {base_summary.cv_percent:.3f}%\n"
                    f"{modified_condition.capitalize()} n={mod_summary.eligible_count}: "
                    f"{mod_summary.mean_hz:.3f} Hz, SD {mod_summary.sample_sd_hz:.3f} Hz, CV {mod_summary.cv_percent:.3f}%\n"
                    f"Signed difference: {signed_diff:+.3f} Hz ({pct_shift:+.2f}%)\n"
                    "Limitation: Added mass or controlled modification shift alone does not establish structural crack or damage.\n"
                )
                (stage_dir / "condition_summary.txt").write_text(summary_txt, encoding="utf-8")
                (stage_dir / "condition_comparison.json").write_text(
                    json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
                )

                vals = [
                    np.array([float(x.analysis_record["qualified_fd_hz"]) for x in base_inc]),
                    np.array([float(x.analysis_record["qualified_fd_hz"]) for x in mod_inc]),
                ]
                fig, ax = plt.subplots(figsize=(7, 5))
                _boxplot_compat(ax, vals, [baseline_condition.capitalize(), modified_condition.capitalize()])
                ax.set(
                    ylabel="Qualified damped frequency (Hz)",
                    title=f"WingGuard WG-S03 | {setup_id} ({clean_mode}) controlled-condition comparison",
                )
                ax.grid(alpha=0.25)
                fig.tight_layout()
                fig.savefig(stage_dir / "condition_comparison.png", dpi=160)
                plt.close(fig)

                files_map = {fname: _sha256_file(stage_dir / fname) for fname in REQUIRED_COMPARISON_FILES}
                commit_doc = {
                    "schema_version": SCHEMA_VERSION,
                    "software": SOFTWARE_LABEL,
                    "committed": True,
                    "committed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "comparison_identity": cmp_identity,
                    "files": files_map,
                }
                (stage_dir / "comparison_commit.json").write_text(
                    json.dumps(commit_doc, indent=2, sort_keys=True), encoding="utf-8"
                )

                published: Dict[str, str] = {}
                for fname in REQUIRED_COMPARISON_FILES:
                    target = out_path / fname
                    os.replace(stage_dir / fname, target)
                    published[fname] = str(target)
                os.replace(stage_dir / "comparison_commit.json", commit_path)
                result.output_files = published
            finally:
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
        finally:
            _release_lock(lock_path)

    return result
