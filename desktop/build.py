"""Build from the exact published, sanitized Windows R5 release on Windows x64."""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BUILD=ROOT/"desktop-build"
ASSET="https://github.com/AshwinVibhuti-1509/WingGuard-Cloud/releases/download/v1.0.0/WingGuard-Local-Windows-R5.zip"
DIGEST="8a2878f1c9632fc474a79371bc163f607cbdecb26fff293ccddd20e76c7b5ffa"
def run(*args, cwd=None):
    subprocess.run([str(x) for x in args],cwd=cwd,check=True)
def main():
    if sys.platform!="win32" or sys.version_info[:2]!=(3,12):
        raise SystemExit("Run with Windows x64 CPython 3.12.")
    if BUILD.exists():
        raise SystemExit("desktop-build exists. Rename it before rebuilding; existing output will not be overwritten.")
    BUILD.mkdir()
    archive=BUILD/"baseline.zip"
    urllib.request.urlretrieve(ASSET,archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=DIGEST:
        raise SystemExit("Published baseline digest mismatch.")
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if not (BUILD/member.filename).resolve().is_relative_to(BUILD.resolve()):
                raise SystemExit("Unsafe archive path.")
        z.extractall(BUILD)
    source=BUILD/"WingGuard-Local-Windows"
    run(sys.executable,"-m","venv",BUILD/".venv")
    py=BUILD/".venv"/"Scripts"/"python.exe"
    run(py,"-m","pip","install","--no-index","--find-links",source/"wheels","-r",source/"requirements-windows-py312.txt")
    run(py,"-m","pip","install","pyinstaller==6.15.0")
    shutil.copy2(HERE/"launcher.py",source/"desktop_launcher.py")
    args=[py,"-m","PyInstaller","--noconfirm","--clean","--onedir","--windowed","--name","WingGuard",
          "--distpath",BUILD/"dist","--workpath",BUILD/"work","--specpath",BUILD,
          "--paths",source,"--collect-data","jsonschema_specifications","--copy-metadata","jsonschema",
          "--copy-metadata","jsonschema-specifications","--collect-submodules","serial.tools",
          "--hidden-import","uvicorn.logging","--hidden-import","uvicorn.loops.asyncio",
          "--hidden-import","uvicorn.protocols.http.h11_impl","--hidden-import","uvicorn.lifespan.on",
          "--hidden-import","matplotlib.backends.backend_agg","--hidden-import","studio.analysis.legacy"]
    for rel in ("ui/dist","geometry","historical_data","recordings","evaluation_reports","demo_simulation","evidence","studio/records.schema.json"):
        path=source/rel
        if not path.exists(): raise SystemExit("Missing bundle resource: "+rel)
        dest=rel if path.is_dir() else str(Path(rel).parent)
        args.extend(["--add-data",str(path)+os.pathsep+dest])
    run(*args,source/"desktop_launcher.py",cwd=source)
    app=BUILD/"dist"/"WingGuard"
    # Preserve package license texts from the actual build environment for review.
    notices=app/"THIRD_PARTY_NOTICES"
    notices.mkdir()
    site=BUILD/".venv"/"Lib"/"site-packages"
    for info in site.glob("*.dist-info"):
        for p in info.rglob("*"):
            if p.is_file() and ("licenses" in p.relative_to(info).parts or p.name.lower().startswith(("license","licence","notice","copying"))):
                target=notices/info.name/p.relative_to(info)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,target)
    for rel in ("RECORDED_DATA_PROVENANCE.json","DISTRIBUTION_TESTS.txt"):
        shutil.copy2(source/rel,app/rel)
    shutil.copy2(source/"ui"/"package-lock.json",notices/"frontend-package-lock.json")
    (app/"START_HERE.txt").write_text(
        "WINGGUARD R5 PORTABLE WINDOWS CANDIDATE\nExtract the entire ZIP; double-click WingGuard.exe. "
        "Keep the native controller open while the Studio browser/app window is in use. "
        "No separate Python installation is required. Local data: %LOCALAPPDATA%\\WingGuard\\R5. "
        "Close Arduino Serial Monitor and other local WingGuard instances before using passive acquisition. "
        "Keep unverified actuator systems separate. No experimental FRF, damage or safety conclusions. "
        "Unsigned build candidate; review redistribution rights and perform physical Windows verification before publication.\n",
        encoding="utf-8")
    report=BUILD/"desktop-smoke.json"
    run(app/"WingGuard.exe","--smoke-test",report)
    result=json.loads(report.read_text())
    if result.get("status")!="PASS" or not result.get("frozen"):
        raise SystemExit("Frozen application smoke test did not pass.")
    shutil.copy2(report,app/"desktop-smoke.json")
    manifest=app/"SHA256SUMS.txt"
    manifest.write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(app).as_posix()+"\n"
                                for p in sorted(app.rglob("*")) if p.is_file() and p!=manifest),encoding="utf-8")
    out=BUILD/"WingGuard-Windows-x64-Portable"
    shutil.make_archive(str(out),"zip",root_dir=app.parent,base_dir=app.name)
    zip_path=out.with_suffix(".zip")
    (BUILD/"portable-sha256.txt").write_text(hashlib.sha256(zip_path.read_bytes()).hexdigest()+"  "+zip_path.name+"\n")
    print("Native frozen smoke test passed:",zip_path)
if __name__=="__main__":
    main()
