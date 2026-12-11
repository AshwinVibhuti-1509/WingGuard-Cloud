"""WingGuard portable desktop controller; original scientific engine stays unchanged."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "WingGuard" / "R5"
if not getattr(sys, "frozen", False):
    ROOT = Path(__file__).resolve().parent

def request(url, data=None, timeout=90):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()

def seed(data):
    data.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "recordings").rglob("*.txt"):
        target = data / "recordings" / source.relative_to(ROOT / "recordings")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("xb") as handle:
                handle.write(source.read_bytes())
        except FileExistsError:
            pass

def start(data):
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(data / "matplotlib")
    os.environ["WINGGUARD_LAB_DIR"] = str(data)
    os.environ["WINGGUARD_DATA_DIR"] = str(data / "data_store")
    seed(data)
    import uvicorn
    from studio.api.app import create_app
    from starlette.responses import JSONResponse
    app = create_app(data_dir=data / "data_store", geometry_dir=ROOT / "geometry",
                     historical_dir=ROOT / "historical_data", ui_dist_dir=ROOT / "ui" / "dist")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    @app.middleware("http")
    async def local_only(req, call_next):
        if (req.headers.get("host") != f"127.0.0.1:{port}"
                or req.headers.get("origin") not in (None, url)
                or req.headers.get("sec-fetch-site") == "cross-site"):
            return JSONResponse({"detail": "Local Studio requests only."}, status_code=403)
        return await call_next(req)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, loop="asyncio",
                           http="h11", ws="none", lifespan="on", log_level="warning",
                           access_log=False, timeout_graceful_shutdown=5)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        for _ in range(120):
            if not thread.is_alive():
                raise RuntimeError("Local engine stopped during startup.")
            try:
                if json.loads(request(url + "/api/v1/health", timeout=1))["status"] == "ok":
                    return server, thread, sock, url
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(.25)
        raise RuntimeError("Local engine health check timed out.")
    except BaseException:
        stop(server, thread, sock)
        raise

def stop(server, thread, sock):
    server.should_exit = True
    thread.join(timeout=10)
    if thread.is_alive():
        server.force_exit = True
        thread.join(timeout=3)
    sock.close()

def smoke(data):
    server, thread, sock, url = start(data)
    try:
        health = json.loads(request(url + "/api/v1/health"))
        assert health["status"] == "ok" and health["components"]["pyserial"], health
        assert b"WingGuard" in request(url + "/")
        library = json.loads(request(url + "/api/r4/recordings"))["recordings"]
        ref = [r["id"] for r in library if r["group"] == "Reference"]
        mod = [r["id"] for r in library if r["group"] == "Modified"]
        assert len(ref) == 11 and len(mod) == 13
        assert all(r["completion"] == "COMPLETE" and r["samples"] == 3200 for r in library)
        result = json.loads(request(url + "/api/r4/compare", {"reference": ref, "modified": mod}))
        st = result["result"]["stats"]
        assert result["result"]["peak_ratio_threshold"] == 6.0 and not result["validated"]
        assert st["Reference"]["n"] == st["Modified"]["n"] == 2
        assert abs(st["Reference"]["mean"] - 67.6318670282325) < .001
        assert abs(st["Modified"]["mean"] - 95.4389432580361) < .001
        assert b"WingGuard" in request(url + result["report_url"])
        assert request(url + result["zip_url"]).startswith(b"PK")
        assert len(request(url + "/geometry/WingGuard_W01_PLA_review_mm.stl")) > 1000
        assert b"WingGuard" in request(url + "/evaluation_reports/index.html")
        try:
            urllib.request.urlopen(urllib.request.Request(url + "/api/r4/recordings",
                                   headers={"Origin":"https://example.invalid"}), timeout=5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
        else:
            raise AssertionError("Unexpected cross-origin access")
        return {"status":"PASS","recordings":24,"reference":11,"modified":13,
                "accepted":4,"frequency":st,"report_export":True,"loopback_guard":True,
                "hardware_tested":False,"gui_tested":False,"frozen":bool(getattr(sys,"frozen",False))}
    finally:
        stop(server, thread, sock)

def open_studio(url):
    # Dedicated browser app window if Edge or Chrome is already installed.
    for env in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(env)
        if not base:
            continue
        for rel in ("Microsoft/Edge/Application/msedge.exe","Google/Chrome/Application/chrome.exe"):
            exe = Path(base) / rel
            if exe.is_file():
                try:
                    subprocess.Popen([str(exe), "--app=" + url], close_fds=True)
                    return
                except OSError:
                    continue
    webbrowser.open(url)

def gui():
    import tkinter as tk
    from tkinter import messagebox
    import msvcrt
    DATA.mkdir(parents=True, exist_ok=True)
    lock = (DATA / "instance.lock").open("a+b")
    try:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            messagebox.showinfo("WingGuard", "WingGuard is already running. Use its existing controller.")
            return
        root = tk.Tk()
        root.title("WingGuard Local Studio")
        root.geometry("530x310")
        root.configure(bg="#101b2b")
        tk.Label(root,text="WINGGUARD",font=("Segoe UI",24,"bold"),bg="#101b2b",fg="#00d4f5").pack(pady=(22,0))
        tk.Label(root,text="STRUCTURAL INTELLIGENCE · R5 DESKTOP",font=("Segoe UI",10),bg="#101b2b",fg="#ff9500").pack(pady=(0,15))
        status=tk.StringVar(value="Starting local scientific engine…")
        tk.Label(root,textvariable=status,bg="#101b2b",fg="#e6edf7",wraplength=480).pack(pady=12)
        state={"engine":None,"error":None,"starting":True}
        def boot():
            try:
                state["engine"]=start(DATA)
            except Exception:
                state["error"]=traceback.format_exc()
                (DATA/"startup-error.txt").write_text(state["error"],encoding="utf-8")
            finally:
                state["starting"]=False
        def launch():
            if state["engine"]:
                open_studio(state["engine"][3])
        button=tk.Button(root,text="Open Studio",command=launch,state="disabled",width=24)
        button.pack(pady=4)
        tk.Button(root,text="Open recordings and reports folder",command=lambda:os.startfile(str(DATA)),width=35).pack(pady=4)
        tk.Label(root,text="Keep this controller open while using Studio.",bg="#101b2b",fg="#a8bcd2").pack(pady=8)
        def close():
            if state["starting"]:
                messagebox.showinfo("WingGuard","Engine initialization is in progress.")
                return
            if state["engine"]:
                try:
                    capture=json.loads(request(state["engine"][3]+"/api/r4/capture/status",timeout=2))
                    if capture.get("state") in ("running","starting","recording","capturing"):
                        messagebox.showinfo("WingGuard","Wait for the current passive recording to complete before closing.")
                        return
                except Exception:
                    pass
                stop(*state["engine"][:3])
            root.destroy()
        def poll():
            if state["starting"]:
                root.after(200,poll)
            elif state["engine"]:
                status.set("Engine online · "+state["engine"][3])
                button.config(state="normal")
                launch()
            else:
                status.set("Startup failed. See startup-error.txt in the data folder.")
        root.protocol("WM_DELETE_WINDOW",close)
        threading.Thread(target=boot,daemon=True).start()
        root.after(200,poll)
        root.mainloop()
    finally:
        lock.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke-test",type=Path)
    args=p.parse_args()
    log_dir=DATA if not args.smoke_test else args.smoke_test.resolve().parent
    log_dir.mkdir(parents=True,exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        log=(log_dir/"desktop-engine.log").open("a",encoding="utf-8",buffering=1)
        sys.stdout=sys.stderr=log
    try:
        if args.smoke_test:
            with tempfile.TemporaryDirectory(prefix="wg-smoke-") as tmp:
                result=smoke(Path(tmp))
            args.smoke_test.write_text(json.dumps(result,indent=2),encoding="utf-8")
        else:
            gui()
    except Exception:
        traceback.print_exc()
        if args.smoke_test:
            args.smoke_test.write_text(json.dumps({"status":"FAIL","error":traceback.format_exc()},indent=2),encoding="utf-8")
        raise SystemExit(1)
