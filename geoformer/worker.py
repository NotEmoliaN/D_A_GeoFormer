"""Local training worker for dashboard-driven control.

Runs on your GPU/CPU machine (the RTX 3060 box) and exposes webhooks that
the Vercel dashboard calls. When you click "Start training" in the dashboard,
it POSTs here; the worker runs ``python -m geoformer ...`` locally using your
.venv312 environment.

Two operating modes:

  *webhook* (default)
      The dashboard's ``/api/training/dispatch`` POSTs to this worker's
      ``/webhook/train`` endpoint. Requires the worker to be reachable from
      the internet (e.g. Cloudflare Tunnel or ngrok).

  *poll* (fallback, works behind NAT)
      The worker polls the dashboard for queued tasks. No inbound firewall
      rules needed.

Run:
    .venv312\\Scripts\\python.exe -m geoformer worker --mode webhook --port 8765

Environment variables (or .env/.env.local values):
    GEOFORMER_WORKER_TOKEN    -- secret token the dashboard sends; worker
                                 verifies it on every webhook (recommended)
    GEOFORMER_PYTHON          -- python executable used to run geoformer
                                 (default: current interpreter / .venv312 python)
    GEOFORMER_REPO_DIR        -- repo root (default: this repo)
    DASHBOARD_URL             -- dashboard to poll in poll mode
                                 (default: https://geoformer.vercel.app)
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import signal
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from db.env import get_env

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(os.environ.get("GEOFORMER_REPO_DIR", Path(__file__).resolve().parent.parent))
DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "https://geoformer.vercel.app").rstrip("/")
WORKER_TOKEN = get_env("GEOFORMER_WORKER_TOKEN", "") or ""
WORKER_PYTHON = os.environ.get(
    "GEOFORMER_PYTHON",
    str(BASE_DIR / ".venv312" / "Scripts" / "python.exe"),
)
# Prefer the active interpreter when it exists; this keeps `python -m geoformer worker`
# working even if GEOFORMER_PYTHON is not set.
if not Path(WORKER_PYTHON).exists() and Path(sys.executable).exists():
    WORKER_PYTHON = sys.executable

WORKER_PORT = int(os.environ.get("GEOFORMER_WORKER_PORT", "8765"))
WORKER_HOST = os.environ.get("GEOFORMER_WORKER_HOST", "0.0.0.0")
POLL_INTERVAL = float(os.environ.get("GEOFORMER_POLL_INTERVAL", "30"))


def _geoformer_cmd() -> list[str]:
    """Run geoformer via the configured Python interpreter."""
    return [WORKER_PYTHON, "-m", "geoformer"]


def _cuda_available() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Job model
# ---------------------------------------------------------------------------


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
    command: str          # "train" | "data" | "sync" | "samples" | "doctor" | "up"
    args: list[str]       # extra CLI args
    preset: str = "gpu"
    note: str = ""
    status: JobStatus = JobStatus.QUEUED
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    returncode: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    pid: Optional[int] = None


class JobQueue:
    """Thread-safe in-memory job queue with status tracking."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._current: Optional[Job] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def add(self, command: str, args: list[str], preset: str, note: str) -> Job:
        job = Job(
            id=str(uuid.uuid4())[:8],
            command=command,
            args=args,
            preset=preset,
            note=note,
        )
        with self._lock:
            self._jobs[job.id] = job
        self._ensure_worker()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def _ensure_worker(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self._pop_next()
            if job is None:
                self._stop.wait(1.0)
                continue
            self._run_job(job)

    def _pop_next(self) -> Optional[Job]:
        with self._lock:
            for job in self._jobs.values():
                if job.status == JobStatus.QUEUED:
                    job.status = JobStatus.RUNNING
                    job.started_at = datetime.now(timezone.utc).isoformat()
                    self._current = job
                    return job
        return None

    def _run_job(self, job: Job) -> None:
        cmd = [*_geoformer_cmd(), job.command, *job.args]
        env = dict(os.environ)
        env.setdefault("PYTHONUTF8", "1")

        print(f"[worker] [{job.id}] Running: {' '.join(cmd)}", flush=True)

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            job.pid = proc.pid
            lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                print(line, end="", flush=True)
            proc.wait()
            job.returncode = proc.returncode
            job.stdout = "".join(lines)
            job.finished_at = datetime.now(timezone.utc).isoformat()
            job.status = JobStatus.COMPLETED if proc.returncode == 0 else JobStatus.FAILED
            print(f"[worker] [{job.id}] finished rc={proc.returncode}", flush=True)

            # Best-effort post-training sync so dashboard-triggered runs publish
            # checkpoints/logs without a second manual click.
            should_sync = (
                job.status == JobStatus.COMPLETED
                and job.command in {"train", "up"}
                and job.preset != "smoke"
                and not bool(getattr(job, "no_sync", False))
                and "--no-sync" not in job.args
            )
            if should_sync:
                self._run_post_sync(job, env)
        except Exception as exc:  # noqa: BLE001
            job.returncode = -1
            job.stderr = str(exc)
            job.finished_at = datetime.now(timezone.utc).isoformat()
            job.status = JobStatus.FAILED
            print(f"[worker] [{job.id}] error: {exc}", flush=True)
        finally:
            with self._lock:
                if self._current is job:
                    self._current = None

    def _run_post_sync(self, job: Job, env: dict[str, str]) -> None:
        sync_cmd = [*_geoformer_cmd(), "sync"]
        print(f"[worker] [{job.id}] post-run sync: {' '.join(sync_cmd)}", flush=True)
        try:
            proc = subprocess.run(
                sync_cmd,
                cwd=str(BASE_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=1800,
            )
            tail = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            if tail.strip():
                job.stdout = (job.stdout + "\n[post-sync]\n" + tail)[-200000:]
            if proc.returncode != 0:
                # Don't fail the training job; surface sync failure in output.
                job.stdout = (job.stdout + f"\n[post-sync] failed rc={proc.returncode}\n")[-200000:]
                print(f"[worker] [{job.id}] post-run sync failed rc={proc.returncode}", flush=True)
            else:
                print(f"[worker] [{job.id}] post-run sync complete", flush=True)
        except Exception as exc:  # noqa: BLE001
            job.stdout = (job.stdout + f"\n[post-sync] error: {exc}\n")[-200000:]
            print(f"[worker] [{job.id}] post-run sync error: {exc}", flush=True)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.status == JobStatus.QUEUED:
                job.status = JobStatus.CANCELLED
                job.finished_at = datetime.now(timezone.utc).isoformat()
                return True
            if job.status == JobStatus.RUNNING and job.pid is not None:
                try:
                    os.kill(job.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                job.status = JobStatus.CANCELLED
                job.finished_at = datetime.now(timezone.utc).isoformat()
                return True
            return False

    def stop(self) -> None:
        self._stop.set()


QUEUE = JobQueue()


# ---------------------------------------------------------------------------
# Poll-mode: fetch pending tasks from dashboard
# ---------------------------------------------------------------------------


async def _fetch_dashboard_pending() -> list[dict[str, Any]]:
    """Ask the dashboard for pending training tasks.

    The dashboard doesn't have a dedicated pending-tasks endpoint yet, so we
    synthesize one by checking /api/training/options and comparing run counts.
    For now this returns [] - the webhook is the primary path.
    """
    import urllib.request

    try:
        req = urllib.request.Request(f"{DASHBOARD_URL}/api/training/options")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        if data.get("dispatch_configured"):
            return []
    except Exception:  # noqa: BLE001
        pass
    return []


async def _poll_loop() -> None:
    """Background poll: check dashboard for pending tasks."""
    while not QUEUE._stop.is_set():  # noqa: SLF001
        try:
            pending = await _fetch_dashboard_pending()
            for task in pending:
                QUEUE.add(
                    command=task.get("command", "train"),
                    args=task.get("args", []),
                    preset=task.get("preset", "gpu"),
                    note=task.get("note", ""),
                )
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(POLL_INTERVAL)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="geoformer-worker", version="0.1.0")


def _verify_token(request: Request) -> None:
    token_expected = get_env("GEOFORMER_WORKER_TOKEN", "") or WORKER_TOKEN
    if not token_expected:
        return  # token not required
    auth = request.headers.get("authorization", "")
    token = ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    # Also accept the dashboard's header name.
    if not token:
        token = (request.headers.get("x-geoformer-token") or "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="missing worker token")
    if not hmac.compare_digest(token, token_expected):
        raise HTTPException(status_code=401, detail="invalid token")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "worker": "geoformer-worker",
        "python": WORKER_PYTHON,
        "repo": str(BASE_DIR),
        "cuda": _cuda_available(),
        "token_auth": bool(WORKER_TOKEN),
        "jobs": len(QUEUE.list()),
        "current": QUEUE._current.id if QUEUE._current else None,
    }


@app.post("/webhook/train")
async def webhook_train(request: Request, x_geoformer_token: Optional[str] = Header(None)):
    """Webhook endpoint called by the Vercel dashboard's /api/training/dispatch."""
    _verify_token(request)
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001
        payload = {}

    preset = str(payload.get("preset", "gpu")).lower().strip()
    if preset not in {"gpu", "local", "smoke"}:
        preset = "gpu"
    note = str(payload.get("note", ""))[:500]

    args: list[str] = ["--preset", preset]
    # Avoid double uploads: let worker run one post-run sync.
    if not bool(payload.get("allow_train_upload")):
        args.append("--no-upload")

    job = QUEUE.add(command="train", args=args, preset=preset, note=note)
    return JSONResponse({
        "ok": True,
        "mode": "webhook",
        "job_id": job.id,
        "preset": preset,
        "status": job.status.value,
        "message": f"Job {job.id} queued: geoformer train --preset {preset}",
    })


@app.post("/webhook/data")
async def webhook_data(request: Request):
    """Run geoformer data (download SpaceNet-8 tiles)."""
    _verify_token(request)
    job = QUEUE.add(command="data", args=[], preset="gpu", note="dashboard data download")
    return JSONResponse({"ok": True, "job_id": job.id, "command": "data", "status": job.status.value})


@app.post("/webhook/sync")
async def webhook_sync(request: Request):
    """Run geoformer sync (upload artifacts to Vercel Blob)."""
    _verify_token(request)
    job = QUEUE.add(command="sync", args=[], preset="gpu", note="dashboard artifact sync")
    return JSONResponse({"ok": True, "job_id": job.id, "command": "sync", "status": job.status.value})


@app.post("/webhook/samples")
async def webhook_samples(request: Request):
    """Run geoformer samples (process pending sample uploads)."""
    _verify_token(request)
    job = QUEUE.add(command="samples", args=[], preset="gpu", note="dashboard sample processing")
    return JSONResponse({"ok": True, "job_id": job.id, "command": "samples", "status": job.status.value})


@app.post("/webhook/doctor")
async def webhook_doctor(request: Request):
    """Run geoformer doctor --online."""
    _verify_token(request)
    job = QUEUE.add(command="doctor", args=["--online"], preset="gpu", note="dashboard doctor check")
    return JSONResponse({"ok": True, "job_id": job.id, "command": "doctor", "status": job.status.value})


@app.post("/webhook/up")
async def webhook_up(request: Request):
    """Run geoformer up (full pipeline)."""
    _verify_token(request)
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001
        payload = {}
    preset = str(payload.get("preset", "gpu")).lower().strip()
    if preset not in {"gpu", "local", "smoke"}:
        preset = "gpu"
    job = QUEUE.add(command="up", args=["--preset", preset], preset=preset, note="dashboard full pipeline")
    return JSONResponse({"ok": True, "job_id": job.id, "command": "up", "preset": preset, "status": job.status.value})


@app.get("/jobs")
async def list_jobs():
    return {"jobs": [
        {
            "id": j.id,
            "command": j.command,
            "args": j.args,
            "preset": j.preset,
            "note": j.note,
            "status": j.status.value,
            "created_at": j.created_at,
            "started_at": j.started_at,
            "finished_at": j.finished_at,
            "returncode": j.returncode,
            "pid": j.pid,
            "stdout_tail": j.stdout[-2000:] if j.stdout else "",
            "stderr_tail": j.stderr[-2000:] if j.stderr else "",
        }
        for j in QUEUE.list()
    ]}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = QUEUE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return {
        "id": job.id,
        "command": job.command,
        "args": job.args,
        "preset": job.preset,
        "note": job.note,
        "status": job.status.value,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "returncode": job.returncode,
        "pid": job.pid,
        "stdout": job.stdout,
        "stderr": job.stderr,
    }


@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request):
    _verify_token(request)
    if not QUEUE.cancel(job_id):
        raise HTTPException(status_code=404, detail="job not found or not cancellable")
    return {"ok": True, "job_id": job_id}


@app.on_event("startup")
async def _startup():
    mode = os.environ.get("GEOFORMER_WORKER_MODE", "webhook").lower()
    if mode == "poll":
        asyncio.create_task(_poll_loop())


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="geoformer worker")
    parser.add_argument("--mode", choices=["webhook", "poll"], default="webhook")
    parser.add_argument("--host", default=WORKER_HOST)
    parser.add_argument("--port", type=int, default=WORKER_PORT)
    parser.add_argument("--interval", type=float, default=POLL_INTERVAL)
    args = parser.parse_args()

    os.environ["GEOFORMER_WORKER_MODE"] = args.mode
    os.environ["GEOFORMER_POLL_INTERVAL"] = str(args.interval)

    print(f"[worker] Starting geoformer-worker on {args.host}:{args.port} (mode={args.mode})")
    print(f"[worker] Repo: {BASE_DIR}")
    print(f"[worker] Python: {WORKER_PYTHON}")
    print(f"[worker] Dashboard: {DASHBOARD_URL}")
    print(f"[worker] Token auth: {'enabled' if (get_env('GEOFORMER_WORKER_TOKEN','') or WORKER_TOKEN) else 'disabled (set GEOFORMER_WORKER_TOKEN to require auth)'}")
    print(f"[worker] Webhook URL: http://{args.host}:{args.port}/webhook/train")
    print()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
