"""Atomic offline report bundle publisher (D05, D09, A10).

Produces a self-contained offline report ZIP containing:
- report.html (zero external CDN or network requests)
- numerical_payload.json (deterministic numerical summary)
- summary_table.csv
- plots/*.png (copied from immutable analysis derivatives)
- manifest.json (SHA-256 of every file inside the bundle + input raw digests + software version)

Staged in a temporary directory on the same volume and committed atomically so
an interrupted export is NEVER enumerated as a published report.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import html
import json
import os
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from studio import SCHEMA_VERSION, SOFTWARE_LABEL
from studio.analysis.comparison import ComparisonResult
from studio.analysis.pipeline import AnalysisOutput


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def list_published_reports(reports_dir: Path) -> List[Path]:
    """Enumerate ONLY committed report ZIPs that have a matching committed manifest."""
    reports_dir = Path(reports_dir)
    if not reports_dir.exists():
        return []
    published: List[Path] = []
    for z in sorted(reports_dir.glob("*.zip")):
        if z.name.startswith("."):
            continue
        mf = z.with_suffix(".manifest.json")
        if not mf.exists():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("committed") is True and data.get("zip_sha256") == _sha256_file(z):
                published.append(z)
        except (OSError, ValueError):
            continue
    return published


def publish_report_bundle(
    *,
    analyses: Sequence[AnalysisOutput],
    reports_dir: Path,
    title: str = "WingGuard Structural Intelligence Studio — Scientific Analysis Report",
    comparison: Optional[ComparisonResult] = None,
    report_id: Optional[str] = None,
    inject_failure_before_commit: bool = False,
) -> Dict[str, Any]:
    """Build and atomically commit a self-contained offline report ZIP + external manifest (A10)."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    rid = report_id or f"rep-{uuid.uuid4().hex[:12]}"

    stage_dir = Path(tempfile.mkdtemp(prefix=f".stage_{rid}_", dir=reports_dir))
    bundle_dir = stage_dir / "bundle"
    plots_dir = bundle_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Deterministic numerical payload (excludes volatile timestamps so repeat runs match byte-for-byte)
        numerical_payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "software": SOFTWARE_LABEL,
            "title": title,
            "analyses": [a.analysis_record for a in analyses],
            "comparison": comparison.to_dict() if comparison is not None else None,
        }
        num_json_path = bundle_dir / "numerical_payload.json"
        num_json_bytes = json.dumps(numerical_payload, indent=2, sort_keys=True).encode("utf-8")
        num_json_path.write_bytes(num_json_bytes)
        numerical_sha256 = hashlib.sha256(num_json_bytes).hexdigest()

        # 2. Summary CSV table
        csv_path = bundle_dir / "summary_table.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "analysis_id",
                    "trial_id",
                    "raw_sha256",
                    "origin",
                    "integrity",
                    "eligibility",
                    "units",
                    "fs_median_hz",
                    "fs_endpoint_hz",
                    "candidate_hz",
                    "qualified_fd_hz",
                    "zeta_envelope",
                    "zeta_decrement",
                    "reasons",
                ]
            )
            for a in analyses:
                ar = a.analysis_record
                m = ar["metrics"]
                writer.writerow(
                    [
                        ar["analysis_id"],
                        ar["trial_id"],
                        ar["raw_sha256"],
                        ar["origin"],
                        ar["integrity"],
                        ar["eligibility"],
                        a.trial_record["units"],
                        m["fs_median_hz"],
                        m["fs_endpoint_hz"],
                        ar["candidate_hz"],
                        ar["qualified_fd_hz"],
                        ar["zeta_envelope"],
                        ar["zeta_decrement"],
                        "; ".join(ar["reasons"]),
                    ]
                )

        # 3. Copy plots into bundle
        plot_refs: List[str] = []
        for idx, a in enumerate(analyses):
            if a.plot_path is not None and a.plot_path.exists():
                pname = f"analysis_{idx:03d}_{a.analysis_record['analysis_id']}.png"
                shutil.copy2(a.plot_path, plots_dir / pname)
                plot_refs.append(f"plots/{pname}")

        if comparison is not None and "condition_comparison.png" in comparison.output_files:
            cmp_png = Path(comparison.output_files["condition_comparison.png"])
            if cmp_png.exists():
                shutil.copy2(cmp_png, plots_dir / "condition_comparison.png")
                plot_refs.append("plots/condition_comparison.png")

        # 4. Self-contained offline HTML report (zero external links/CDNs, print-ready for offline PDF export)
        rows_html = []
        meta_rows_html = []
        for a in analyses:
            ar = a.analysis_record
            tr = a.trial_record
            m = ar["metrics"]
            rows_html.append(
                "<tr>"
                f"<td>{html.escape(ar['trial_id'])}</td>"
                f"<td>{html.escape(ar['origin'])}</td>"
                f"<td>{html.escape(ar['integrity'])}</td>"
                f"<td><strong>{html.escape(ar['eligibility'].upper())}</strong></td>"
                f"<td>{ar['candidate_hz'] if ar['candidate_hz'] is not None else 'null'}</td>"
                f"<td>{ar['qualified_fd_hz'] if ar['qualified_fd_hz'] is not None else 'null'}</td>"
                f"<td>{ar['zeta_envelope'] if ar['zeta_envelope'] is not None else 'null'}</td>"
                f"<td>{ar['zeta_decrement'] if ar['zeta_decrement'] is not None else 'null'}</td>"
                f"<td>{html.escape(', '.join(ar['reasons']) or 'none')}</td>"
                "</tr>"
            )
            meta_rows_html.append(
                "<tr>"
                f"<td>{html.escape(tr['trial_id'])}</td>"
                f"<td>{html.escape(str(tr.get('setup_id') or 'unregistered'))}</td>"
                f"<td>{html.escape(str(tr.get('condition_id') or 'unspecified'))}</td>"
                f"<td>{html.escape(tr['units'])}</td>"
                f"<td>{m['sample_count']}</td>"
                f"<td>{m['duration_s'] if m['duration_s'] is not None else 'null'} s</td>"
                f"<td>{m['fs_median_hz'] if m['fs_median_hz'] is not None else 'null'} Hz</td>"
                f"<td>{html.escape(str(m['timing']))} / {html.escape(str(m['clipping']))} / {html.escape(str(m['event']))} / {html.escape(str(m['decay']))}</td>"
                "</tr>"
            )

        cmp_html = (
            "<p>No controlled-condition comparison attached to this report bundle.</p>"
        )
        if comparison is not None:
            bg = comparison.baseline_group
            mg = comparison.modified_group
            cmp_html = (
                f"<p><strong>Eligible:</strong> {comparison.eligible} | "
                f"<strong>Setup:</strong> {html.escape(str(comparison.setup_id))} ({html.escape(str(comparison.setup_revision))}) | "
                f"<strong>Mode Label:</strong> {html.escape(str(comparison.mode_label))}</p>"
                "<table><thead><tr><th>Group</th><th>Attempted</th><th>Eligible</th><th>Mean (Hz)</th><th>Sample SD (Hz)</th><th>CV (%)</th></tr></thead><tbody>"
                f"<tr><td>Reference ({html.escape(bg.condition)})</td><td>{bg.attempted_count}</td><td>{bg.eligible_count}</td><td>{bg.mean_hz}</td><td>{bg.sample_sd_hz}</td><td>{bg.cv_percent}</td></tr>"
                f"<tr><td>Modified ({html.escape(mg.condition)})</td><td>{mg.attempted_count}</td><td>{mg.eligible_count}</td><td>{mg.mean_hz}</td><td>{mg.sample_sd_hz}</td><td>{mg.cv_percent}</td></tr>"
                "</tbody></table>"
                f"<p><strong>Signed Shift:</strong> {comparison.signed_diff_hz} Hz | "
                f"<strong>Relative Shift:</strong> {comparison.percent_shift}% | "
                f"<strong>Reasons:</strong> {html.escape(', '.join(comparison.reasons) or 'none')}</p>"
            )

        imgs_html = "".join(
            f'<figure><img src="{html.escape(p)}" style="max-width:100%;border:1px solid #cbd5e1;"><figcaption>{html.escape(p)}</figcaption></figure>'
            for p in plot_refs
        )

        report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #1b2430; line-height: 1.5; }}
h1, h2, h3 {{ color: #0f2942; page-break-after: avoid; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; margin: 12px 0 20px; }}
th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #f1f5f9; }}
.box {{ border: 1px solid #cbd5e1; background: #f8fafc; padding: 10px 14px; border-radius: 6px; margin: 12px 0; }}
figure {{ page-break-inside: avoid; margin: 16px 0; }}
@media print {{
  body {{ margin: 12mm; font-size: 11pt; }}
  .no-print {{ display: none; }}
}}
</style>
</head>
<body>
<div class="no-print box"><strong>Offline Printable Report:</strong> Zero external network/CDN dependencies. Use Browser Print (Ctrl+P / Save as PDF) for offline PDF export.</div>
<h1>{html.escape(title)}</h1>
<p><strong>Software:</strong> {html.escape(SOFTWARE_LABEL)} | <strong>Schema:</strong> {SCHEMA_VERSION}<br>
<strong>Numerical Payload SHA-256:</strong> <code>{numerical_sha256}</code></p>

<h2>1. Project, Specimen &amp; Sensor Configuration</h2>
<div class="box">
  <strong>Project:</strong> WingGuard Structural Intelligence Studio (RVCE Data Science &amp; Aerospace Engineering EL)<br>
  <strong>Specimen:</strong> WingGuard W01 (NACA 2412, 3D-printed PLA design geometry; 200 mm overall span, 170 mm free span, 30 mm reinforced root, 90 mm chord, 13.5 mm root block thickness)<br>
  <strong>Sensor Hardware:</strong> ESP32 + ADXL345 (WG3-1.0, 4-wire SPI Mode 3, ±16 g FULL_RES, 0.0039 g/count, nominal 400 Hz ODR)
</div>

<h2>2. Acquisition Metadata &amp; Signal Quality Gates</h2>
<table>
<thead><tr><th>Trial ID</th><th>Setup ID</th><th>Condition</th><th>Units</th><th>Samples</th><th>Duration</th><th>Median fs</th><th>Gates (Timing / Clipping / Event / Decay)</th></tr></thead>
<tbody>
{''.join(meta_rows_html)}
</tbody>
</table>

<h2>3. Spectral, Natural Frequency &amp; Dual-Method Damping Results</h2>
<table>
<thead><tr><th>Trial ID</th><th>Origin</th><th>Integrity</th><th>Eligibility</th><th>Candidate (Hz)</th><th>Qualified fd (Hz)</th><th>ζ Envelope</th><th>ζ Decrement</th><th>Refusal / Gate Reasons</th></tr></thead>
<tbody>
{''.join(rows_html)}
</tbody>
</table>

<h2>4. Statistical Repeatability &amp; Controlled Structural Comparison</h2>
{cmp_html}

<h2>5. Diagnostic Time-Series, FFT, Welch PSD &amp; Damping Figures</h2>
{imgs_html or '<p>No figure PNGs attached.</p>'}

<h2>6. Mathematical Modelling, Spatial Mapping &amp; Scientific Limitations</h2>
<ul>
  <li><strong>Spectral &amp; Damping Engine:</strong> One-sided Hann-windowed FFT, Welch PSD (Parseval-checked), and dual-method damping (Hilbert envelope regression vs. same-sign log decrement) with strict fs/f₀ ≥ 6.0, ≥ 5 cycles, R² ≥ 0.95, 5× noise floor, and ≤ max(0.002, 10%) agreement gates.</li>
  <li><strong>Spatial Response &amp; Theoretical Models:</strong> Bilinear/bicubic regular-grid interpolation (strictly non-extrapolative), SDOF free/FRF models, and Euler-Bernoulli/Saint-Venant cantilever modes are isolated in the theoretical namespace and never substituted for measured wing mode shapes.</li>
  <li><strong>Limitations:</strong> WG3-1.0 provides no calibrated force/excitation channel; therefore experimental H₁ FRF and experimental mode shapes remain unavailable. Added-mass frequency shifts do not constitute crack diagnosis or aircraft structural certification.</li>
</ul>

<h2>7. Individual Contribution Statement (EL Evaluation)</h2>
<p>Record team member roles, hardware/software modules implemented, and experimental verification evidence per <code>docs/CONTRIBUTION_TEMPLATE.md</code>.</p>
</body>
</html>
"""
        (bundle_dir / "report.html").write_text(report_html, encoding="utf-8")

        # 5. Internal manifest describing every file and originating run
        files_manifest: Dict[str, str] = {}
        for p in sorted(bundle_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(bundle_dir).as_posix()
                files_manifest[rel] = _sha256_file(p)

        internal_manifest = {
            "schema_version": SCHEMA_VERSION,
            "report_id": rid,
            "software": SOFTWARE_LABEL,
            "exported_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "numerical_payload_sha256": numerical_sha256,
            "input_raw_sha256s": sorted({a.analysis_record["raw_sha256"] for a in analyses}),
            "files": files_manifest,
        }
        (bundle_dir / "manifest.json").write_text(
            json.dumps(internal_manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

        # 6. Build ZIP inside staging directory
        stage_zip = stage_dir / f"{rid}.zip"
        with zipfile.ZipFile(stage_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(bundle_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(bundle_dir).as_posix())

        if inject_failure_before_commit:
            raise OSError("Injected interruption before report commit")

        zip_sha256 = _sha256_file(stage_zip)
        final_zip = reports_dir / f"{rid}.zip"
        final_manifest = reports_dir / f"{rid}.manifest.json"
        stage_ext_manifest = stage_dir / f"{rid}.manifest.json"

        ext_manifest = {
            "report_id": rid,
            "committed": True,
            "zip_file": final_zip.name,
            "zip_sha256": zip_sha256,
            "numerical_payload_sha256": numerical_sha256,
            "software": SOFTWARE_LABEL,
        }
        stage_ext_manifest.write_text(json.dumps(ext_manifest, indent=2, sort_keys=True), encoding="utf-8")

        # Atomic commit: ZIP first, committed manifest LAST
        os.replace(stage_zip, final_zip)
        os.replace(stage_ext_manifest, final_manifest)

        return {
            "report_id": rid,
            "zip_path": str(final_zip),
            "manifest_path": str(final_manifest),
            "zip_sha256": zip_sha256,
            "numerical_payload_sha256": numerical_sha256,
            "committed": True,
        }
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
