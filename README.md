# WingGuard Cloud

![Illustrative wing and vibration signal](docs/media/banner.svg)

**Recorded structural-response analysis and an engineering review workspace for an academic wing experiment.**

Python · FastAPI · NumPy · SciPy · Browser visualization

> **Review candidate, not an approved public deployment.** The cloud application is gated by default. Team approval, data/privacy review and third-party licensing clearance remain prerequisites for a public release. The repository contains recorded experimental artifacts; their public-distribution suitability has not been independently established.

## What the software does

WingGuard's software supports examination of recorded wing vibration responses. The cloud review edition isolates recorded evidence and selected analysis functions from the original local R5 studio. It provides a launchpad for the review experience and does not expose serial hardware access or persistent mutation endpoints through the cloud server.

| Component | Scope |
|---|---|
| Recorded review | Browse archived experiment evidence and selected analysis results |
| Browser comparison | Local transcript import and two-condition response comparisons |
| Browser acquisition preview | Separate Web Serial prototype; not a validated deployed workflow |
| Local R5 studio | Established evaluation fallback, separate from this cloud package |

The comparison preview reports six archived recordings checked against stored R5 results (four accepted, two rejected). This is a documented limited comparison, not independently reproduced here. Browser hardware, deployment and wider experimental validation remain open.

The signal summaries are exploratory. This project does not establish an experimental frequency-response function, validated modal identification, structural certification or flightworthiness.

## Review locally

See [START_HERE.txt](START_HERE.txt) for the existing Windows review procedure and prerequisites. The launcher reuses the original R5 Python environment; this repository is not a self-contained Windows executable.

The documented local launchpad is `http://127.0.0.1:8015/`. Public deployment and distribution of the Windows package require separate approval.

## Implementation map

| Path | Responsibility |
|---|---|
| `cloud_app.py` | Gated FastAPI review application |
| `studio/` | Analysis engine and API components |
| `ui/` | Browser interface |
| `geometry/` | Review geometry |
| `snapshots/` | Recorded review snapshots |
| `requirements.txt` | Pinned Python dependencies |

See the [browser acquisition preview](BROWSER_ACQUISITION_PREVIEW.md) and [browser comparison preview](BROWSER_COMPARISON_PREVIEW.md) for the documented checks and unresolved limitations.

## Project contributions

| Contributor | Responsibility |
|---|---|
| Ashwin Vibhuti | Sole student software developer; AI-assisted implementation, integration and software review, including Claude-assisted fixes |
| Siddhant Patil, Yuvraj Singh Saini and Pranav Potdar | Collective non-software contributions: physical assembly, material acquisition, shop visits and experiment logistics |

An academic team project with distinct hardware and software responsibilities. The maintainer reports that teammates consented to portfolio sharing. No individual hardware task allocation is inferred. Separate data/privacy, deployment and third-party licensing gates remain in place.

## Release and data boundaries

The review package is not a public deployment authorization. Preserve the original evaluation record; do not expose private capture logs, private downloads or reports, or enable the release gate without the required review. Existing third-party materials retain their respective licensing requirements. This README grants no new blanket license.
