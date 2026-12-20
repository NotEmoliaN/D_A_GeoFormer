"""``geoformer`` command line: the GPU-machine client for this project.

Subcommands
-----------
doctor   environment report (Python, torch/CUDA, deps, DB, Blob, disk, data)
init     write DATABASE_URL / BLOB_READ_WRITE_TOKEN to a dotenv file
data     download SpaceNet-8 tiles (and optionally sync the tile table)
train    run train.py with a GPU/local/smoke preset, auto-upload artifacts
sync     upload checkpoints/logs to Vercel Blob (and optionally re-sync tiles)
samples  process pending sample uploads with the local checkpoint
watch    keep processing pending samples as they arrive
up       the whole pipeline in one command: doctor -> data -> train -> samples
worker   run local dashboard-driven training worker

The CLI deliberately wraps the existing scripts instead of reimplementing
them: train.py stays the one training loop, prepare_real_data.py the one
downloader, and so on.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from db.env import get_env

try:
    import tomllib  # py>=3.11
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENV = BASE_DIR / ".env"
DEFAULT_DATA_DIR = BASE_DIR / "real_sn8_dataset_full"
DEFAULT_CHECKPOINT = BASE_DIR / "checkpoints" / "best.pt"
DASHBOARD_URL = "https://geoformer.vercel.app"


@dataclass(frozen=True)
class Preset:
    name: str
    epochs: int
    batch_size: int
    lr: float
    num_workers: int
    max_tiles: int
    no_cache: bool
    note: str


PRESETS: dict[str, Preset] = {
    # A6000 / 4090 / 3090 class: the real thesis run.
    "gpu": Preset(
        name="gpu",
        epochs=200,
        batch_size=8,
        lr=3e-4,
        num_workers=4,
        max_tiles=0,
        no_cache=False,
        note="full training on a real CUDA GPU (200 epochs, cached tiles)",
    ),
    # A CPU-only machine or a quick correctness proof on a laptop.
    "local": Preset(
        name="local",
        epochs=5,
        batch_size=2,
        lr=3e-4,
        num_workers=0,
        max_tiles=40,
        no_cache=False,
        note="small local/CPU run (40 tiles, 5 epochs) to prove the loop works",
    ),
    # Sub-minute wiring smoke: reaches the DB/Blob logging + upload path.
    "smoke": Preset(
        name="smoke",
        epochs=1,
        batch_size=2,
        lr=3e-4,
        num_workers=0,
        max_tiles=8,
        no_cache=True,
        note="one-epoch smoke test on 8 tiles (no cache, no artifact upload)",
    ),
}


def _python() -> str:
    return sys.executable


def _run(cmd: list[str], *, cwd: Path = BASE_DIR, check: bool = True, env: dict[str, str] | None = None) -> int:
    printable = " ".join(_quote(c) for c in cmd)
    print(f"\n$ {printable}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.returncode


def _quote(arg: str) -> str:
    if not arg:
        return '""'
    if any(ch in arg for ch in " \t\"'"):
        return '"' + arg.replace('"', '\\"') + '"'
    return arg


def _read_version() -> str:
    pyproject = BASE_DIR / "pyproject.toml"
    if not pyproject.is_file():
        return "0.0.0"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return str(data.get("project", {}).get("version", "0.0.0"))


def _fmt_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024 or unit == "TB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{int(num)} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


def _status(ok: bool | None) -> str:
    if ok is True:
        return "OK"
    if ok is False:
        return "NO"
    return "--"


def _print_row(label: str, ok: bool | None, detail: str) -> None:
    print(f"  [{_status(ok):>2}] {label:<18} {detail}")


def _load_env_file(env_path: Path) -> None:
    """Populate os.environ from a dotenv file without overriding real env vars."""
    if not env_path.is_file():
        return
    try:
        from db.env import _decode  # type: ignore

        text = _decode(env_path.read_bytes())
    except Exception:
        return
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value


def _resolve_env_file(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    return DEFAULT_ENV


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace, extra: list[str]) -> int:
    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)

    print(f"geoformer {_read_version()}  doctor")
    print(f"  repo: {BASE_DIR}")
    print(f"  env:  {env_path} ({'present' if env_path.is_file() else 'missing'})")

    py_ok = sys.version_info >= (3, 11)
    _print_row("python", py_ok, f"{sys.version.split()[0]} ({sys.executable})")

    try:
        import torch  # type: ignore

        cuda = bool(torch.cuda.is_available())
        if cuda:
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory
            detail = f"torch {torch.__version__}  cuda={torch.version.cuda}  gpu={name} ({_fmt_bytes(mem)})"
        else:
            detail = f"torch {torch.__version__}  cuda={'not available' if torch.version.cuda else 'cpu-only build'}"
        _print_row("torch/cuda", cuda, detail)
    except Exception as exc:  # noqa: BLE001
        cuda = False
        _print_row("torch/cuda", False, f"torch not importable: {exc}")

    for mod, label in (("fastapi", "fastapi"), ("psycopg2", "psycopg2"), ("rasterio", "rasterio")):
        try:
            __import__(mod)
            _print_row(label, True, "import ok")
        except Exception as exc:  # noqa: BLE001
            _print_row(label, False, f"missing ({exc.__class__.__name__})")

    db_url = get_env("DATABASE_URL")
    if not db_url:
        _print_row("database", False, "DATABASE_URL not set")
    elif not args.online:
        _print_row("database", None, "DATABASE_URL set (use --online to test connection)")
    else:
        try:
            import psycopg2  # type: ignore

            conn = psycopg2.connect(db_url, connect_timeout=8)
            conn.close()
            _print_row("database", True, "connected")
        except Exception as exc:  # noqa: BLE001
            _print_row("database", False, f"connect failed: {exc.__class__.__name__}: {exc}")

    blob = get_env("BLOB_READ_WRITE_TOKEN")
    if not blob:
        _print_row("blob token", False, "BLOB_READ_WRITE_TOKEN not set")
    else:
        _print_row("blob token", True, "set")

    usage = shutil.disk_usage(BASE_DIR)
    _print_row("disk free", usage.free > 10 * 1024**3, f"{_fmt_bytes(usage.free)} free on {BASE_DIR.drive or '/'}")

    data_dir = Path(args.data_dir)
    index = data_dir / "index.json"
    if index.is_file():
        try:
            n = len(json.loads(index.read_text(encoding="utf-8")))
            _print_row("dataset", n > 0, f"{n} tiles indexed at {data_dir}")
        except Exception as exc:  # noqa: BLE001
            _print_row("dataset", False, f"index unreadable: {exc}")
    else:
        _print_row("dataset", False, f"no index at {index} (run: geoformer data)")

    ckpt = Path(args.checkpoint)
    _print_row("checkpoint", ckpt.is_file() if ckpt.exists() else None, f"{ckpt} ({'present' if ckpt.is_file() else 'missing'})")

    worker_token = get_env("GEOFORMER_WORKER_TOKEN")
    _print_row("worker token", bool(worker_token), "set" if worker_token else "not set (webhook auth disabled)")

    print()
    if not cuda:
        print("Note: CUDA GPU not detected. Training will be slow on CPU; use --preset local/smoke.")
    return 0


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


def _upsert_env(path: Path, updates: dict[str, str]) -> None:
    lines: list[str] = []
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        raw = line
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            out.append(raw)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if key in updates:
            out.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            out.append(raw)
    for key, value in updates.items():
        if key not in seen:
            out.append(f"{key}={value}")
    path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


def cmd_init(args: argparse.Namespace, extra: list[str]) -> int:
    env_path = _resolve_env_file(args.env_file)
    updates: dict[str, str] = {}

    db = args.database_url or os.environ.get("DATABASE_URL")
    if not db and not args.no_prompt:
        entered = getpass.getpass("DATABASE_URL (input hidden, blank to skip): ").strip()
        if entered:
            db = entered
    if db:
        updates["DATABASE_URL"] = db

    blob = args.blob_token or os.environ.get("BLOB_READ_WRITE_TOKEN")
    if not blob and not args.no_prompt:
        entered = getpass.getpass("BLOB_READ_WRITE_TOKEN (input hidden, blank to skip): ").strip()
        if entered:
            blob = entered
    if blob:
        updates["BLOB_READ_WRITE_TOKEN"] = blob

    worker = args.worker_token or os.environ.get("GEOFORMER_WORKER_TOKEN")
    if not worker and not args.no_prompt:
        entered = getpass.getpass("GEOFORMER_WORKER_TOKEN (input hidden, blank to skip): ").strip()
        if entered:
            worker = entered
    if worker:
        updates["GEOFORMER_WORKER_TOKEN"] = worker

    if not updates:
        print("Nothing to write (no values provided).")
        print(f"Create {env_path} manually or pass --database-url / --blob-token / --worker-token.")
        return 1

    env_path.parent.mkdir(parents=True, exist_ok=True)
    _upsert_env(env_path, updates)
    print(f"Wrote {len(updates)} key(s) to {env_path}: {', '.join(sorted(updates))}")
    print("The file is gitignored; do not commit it.")
    return 0


# ---------------------------------------------------------------------------
# data / train / sync / samples / watch / up
# ---------------------------------------------------------------------------


def cmd_data(args: argparse.Namespace, extra: list[str]) -> int:
    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)
    data_dir = Path(args.data_dir)
    cmd = [
        _python(),
        "prepare_real_data.py",
        "--aoi",
        args.aoi,
        "--n-tiles",
        str(args.n_tiles),
        "--out-dir",
        str(data_dir),
    ]
    _run(cmd)

    if args.sync_tiles:
        from db.env import database_url

        if not database_url():
            print("\n[skip] --sync-tiles requested but DATABASE_URL is not set.")
            return 0
        _run([_python(), "db/sync_tiles.py", "--data-dir", str(data_dir)])
    return 0


def _train_command(args: argparse.Namespace) -> list[str]:
    preset = PRESETS[args.preset]
    data_dir = Path(args.data_dir)
    epochs = args.epochs if args.epochs is not None else preset.epochs
    batch = args.batch_size if args.batch_size is not None else preset.batch_size
    lr = args.lr if args.lr is not None else preset.lr
    workers = args.num_workers if args.num_workers is not None else preset.num_workers
    max_tiles = args.max_tiles if args.max_tiles is not None else preset.max_tiles

    cmd = [
        _python(),
        "train.py",
        "--data-dir",
        str(data_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch),
        "--lr",
        str(lr),
        "--num-workers",
        str(workers),
        "--checkpoint-dir",
        str(args.checkpoint_dir),
    ]
    if max_tiles and max_tiles > 0:
        cmd += ["--max-tiles", str(max_tiles)]
    no_cache = preset.no_cache if args.cache is None else (not args.cache)
    if no_cache:
        cmd += ["--no-cache"]
    if args.extra_args:
        cmd += args.extra_args
    return cmd


def cmd_train(args: argparse.Namespace, extra: list[str]) -> int:
    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)

    preset = PRESETS[args.preset]
    print(f"preset: {preset.name} - {preset.note}")

    data_dir = Path(args.data_dir)
    index = data_dir / "index.json"
    if not index.is_file():
        print(f"\nDataset index not found: {index}")
        print("Run this first:  geoformer data --aoi all --n-tiles 599")
        return 2

    cmd = _train_command(args)
    if args.dry_run:
        print("\n[dry-run] would run:")
        print("  " + " ".join(_quote(c) for c in cmd))
        return 0

    started = time.time()
    rc = _run(cmd, check=False)
    elapsed = time.time() - started
    print(f"\ntraining finished in {elapsed/60:.1f} min (exit {rc})")

    if rc == 0 and not args.no_upload:
        maybe_upload_artifacts(Path(args.checkpoint_dir), args.log_file)
    elif rc == 0 and args.no_upload:
        print("[skip] artifact upload disabled (--no-upload)")
    return rc


def maybe_upload_artifacts(checkpoint_dir: Path, log_file: str | None) -> None:
    from db.env import database_url

    have_db = bool(database_url())
    have_blob = bool(get_env("BLOB_READ_WRITE_TOKEN"))
    if not (have_db or have_blob):
        print("[skip] artifact upload: DATABASE_URL and BLOB_READ_WRITE_TOKEN not set")
        return
    cmd = [_python(), "db/upload_artifacts.py", "--checkpoint-dir", str(checkpoint_dir)]
    if log_file:
        cmd += ["--log-csv", log_file]
    print("\nUploading artifacts (checkpoints/logs) ...")
    rc = _run(cmd, check=False)
    if rc != 0:
        print(f"[warn] artifact upload exited {rc} (training result is still on disk)")

    # Keep dashboard analytics DB table in sync with local training logs.
    if have_db:
        sync_cmd = [_python(), "-c",
            "import json,sys; sys.path.insert(0,'.'); "
            "from dashboard.dashboard_server import _sync_training_log_summaries; "
            "print(json.dumps(_sync_training_log_summaries()))"]
        print("\nSyncing training log summaries to Postgres ...")
        rc2 = _run(sync_cmd, check=False)
        if rc2 != 0:
            print(f"[warn] training-log summary sync exited {rc2}")


def cmd_sync(args: argparse.Namespace, extra: list[str]) -> int:
    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)

    if args.data_dir:
        from db.env import database_url

        if database_url():
            _run([_python(), "db/sync_tiles.py", "--data-dir", str(args.data_dir)], check=False)
        else:
            print("[skip] tile sync: DATABASE_URL not set")
    maybe_upload_artifacts(Path(args.checkpoint_dir), args.log_file)
    # Also sync training log summaries even when artifact upload was skipped.
    if bool(get_env("DATABASE_URL")):
        sync_cmd = [_python(), "-c",
            "import json,sys; sys.path.insert(0,'.'); "
            "from dashboard.dashboard_server import _sync_training_log_summaries; "
            "print(json.dumps(_sync_training_log_summaries()))"]
        print("\nSyncing training log summaries to Postgres ...")
        _run(sync_cmd, check=False)
    return 0


def cmd_samples(args: argparse.Namespace, extra: list[str]) -> int:
    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)
    cmd = [_python(), "db/process_pending_samples.py", "--checkpoint", str(args.checkpoint)]
    if args.once:
        cmd.append("--once")
    _run(cmd)
    return 0


def cmd_watch(args: argparse.Namespace, extra: list[str]) -> int:
    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)
    cmd = [
        _python(),
        "db/process_pending_samples.py",
        "--checkpoint",
        str(args.checkpoint),
        "--watch",
        "--interval",
        str(args.interval),
    ]
    _run(cmd)
    return 0


def cmd_up(args: argparse.Namespace, extra: list[str]) -> int:
    """doctor -> data -> train -> samples."""
    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)

    print("=== geoformer up ===")
    print(f"preset={args.preset} data_dir={args.data_dir} aoi={args.aoi} n_tiles={args.n_tiles}")

    doctor_args = argparse.Namespace(env_file=str(env_path), data_dir=args.data_dir, checkpoint="checkpoints/best.pt", online=True)
    # doctor is advisory; don't hard-fail here unless torch is missing for gpu preset.
    cmd_doctor(doctor_args, [])

    if not args.skip_data:
        data_args = argparse.Namespace(
            env_file=str(env_path), data_dir=args.data_dir, aoi=args.aoi, n_tiles=args.n_tiles, sync_tiles=True
        )
        rc = cmd_data(data_args, [])
        if rc != 0:
            return rc
    else:
        print("[skip] data download (--skip-data)")

    train_args = argparse.Namespace(
        env_file=str(env_path),
        preset=args.preset,
        data_dir=args.data_dir,
        checkpoint_dir="checkpoints",
        log_file=f"training_log_{args.preset}.csv",
        epochs=None,
        batch_size=None,
        lr=None,
        num_workers=None,
        max_tiles=None,
        cache=None,
        no_upload=args.no_upload,
        dry_run=False,
        extra_args=[],
    )
    rc = cmd_train(train_args, [])
    if rc != 0:
        return rc

    if not args.skip_samples:
        if get_env("DATABASE_URL") and get_env("BLOB_READ_WRITE_TOKEN"):
            samples_args = argparse.Namespace(env_file=str(env_path), checkpoint=str(DEFAULT_CHECKPOINT), once=True)
            return cmd_samples(samples_args, [])
        print("[skip] sample processing: DATABASE_URL/BLOB_READ_WRITE_TOKEN not both set")
    else:
        print("[skip] sample processing (--skip-samples)")
    return 0


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------


def cmd_worker(args: argparse.Namespace, extra: list[str]) -> int:
    import uvicorn

    env_path = _resolve_env_file(getattr(args, "env_file", None))
    _load_env_file(env_path)

    # Map CLI args to env vars for the worker module.
    os.environ["GEOFORMER_WORKER_MODE"] = args.mode
    os.environ["GEOFORMER_WORKER_HOST"] = args.host
    os.environ["GEOFORMER_WORKER_PORT"] = str(args.port)
    os.environ["GEOFORMER_POLL_INTERVAL"] = str(args.interval)
    if args.dashboard_url:
        os.environ["DASHBOARD_URL"] = args.dashboard_url.rstrip("/")

    # Import after env loading so worker reads .env values.
    from geoformer.worker import app, WORKER_PYTHON

    token = get_env("GEOFORMER_WORKER_TOKEN")
    dash = os.environ.get("DASHBOARD_URL", DASHBOARD_URL)

    print(f"[worker] Starting geoformer-worker on {args.host}:{args.port} (mode={args.mode})")
    print(f"[worker] Repo: {BASE_DIR}")
    print(f"[worker] Python: {WORKER_PYTHON}")
    print(f"[worker] Dashboard: {dash}")
    print(f"[worker] Token auth: {'enabled' if token else 'disabled (set GEOFORMER_WORKER_TOKEN to require auth)'}")
    print(f"[worker] Webhook URL: http://{args.host}:{args.port}/webhook/train")
    print()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="geoformer", description="GeoFormer GPU-machine CLI")
    p.add_argument("--version", action="version", version=f"geoformer {_read_version()}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check Python/CUDA/deps/DB/Blob/dataset readiness")
    d.add_argument("--online", action="store_true", help="actually connect to Postgres/Blob")
    d.add_argument("--env-file", default=None)
    d.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    d.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    d.set_defaults(func=cmd_doctor)

    i = sub.add_parser("init", help="write secrets into a local .env (gitignored)")
    i.add_argument("--env-file", default=None)
    i.add_argument("--database-url", default=None)
    i.add_argument("--blob-token", default=None)
    i.add_argument("--worker-token", default=None)
    i.add_argument("--no-prompt", action="store_true")
    i.set_defaults(func=cmd_init)

    dt = sub.add_parser("data", help="download SpaceNet-8 tiles")
    dt.add_argument("--aoi", default="all")
    dt.add_argument("--n-tiles", type=int, default=599)
    dt.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    dt.add_argument("--sync-tiles", action="store_true")
    dt.add_argument("--env-file", default=None)
    dt.set_defaults(func=cmd_data)

    tr = sub.add_parser("train", help="run training (wraps train.py)")
    tr.add_argument("--preset", choices=sorted(PRESETS), default="gpu")
    tr.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    tr.add_argument("--checkpoint-dir", default="checkpoints")
    tr.add_argument("--log-file", default="training_log.csv")
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--lr", type=float, default=None)
    tr.add_argument("--num-workers", type=int, default=None)
    tr.add_argument("--max-tiles", type=int, default=None)
    cache = tr.add_mutually_exclusive_group()
    cache.add_argument("--cache", dest="cache", action="store_true")
    cache.add_argument("--no-cache", dest="cache", action="store_false")
    tr.set_defaults(cache=None)
    tr.add_argument("--no-upload", action="store_true", help="skip artifact upload after training")
    tr.add_argument("--dry-run", action="store_true")
    tr.add_argument("--env-file", default=None)
    tr.add_argument("extra_args", nargs=argparse.REMAINDER)
    tr.set_defaults(func=cmd_train)

    sy = sub.add_parser("sync", help="upload checkpoints/logs to Blob and optionally sync tiles")
    sy.add_argument("--checkpoint-dir", default="checkpoints")
    sy.add_argument("--log-file", default="training_log.csv")
    sy.add_argument("--data-dir", default=None)
    sy.add_argument("--env-file", default=None)
    sy.set_defaults(func=cmd_sync)

    sa = sub.add_parser("samples", help="process pending dashboard sample uploads")
    sa.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    sa.add_argument("--once", action="store_true")
    sa.add_argument("--env-file", default=None)
    sa.set_defaults(func=cmd_samples)

    wa = sub.add_parser("watch", help="keep processing pending samples")
    wa.add_argument("--interval", type=float, default=30.0)
    wa.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    wa.add_argument("--env-file", default=None)
    wa.set_defaults(func=cmd_watch)

    up = sub.add_parser("up", help="doctor -> data -> train -> samples")
    up.add_argument("--preset", choices=sorted(PRESETS), default="gpu")
    up.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    up.add_argument("--aoi", default="all")
    up.add_argument("--n-tiles", type=int, default=599)
    up.add_argument("--skip-data", action="store_true")
    up.add_argument("--skip-samples", action="store_true")
    up.add_argument("--no-upload", action="store_true")
    up.add_argument("--env-file", default=None)
    up.set_defaults(func=cmd_up)

    wk = sub.add_parser("worker", help="run local dashboard-driven training worker")
    wk.add_argument("--mode", choices=["webhook", "poll"], default="webhook")
    wk.add_argument("--host", default="0.0.0.0")
    wk.add_argument("--port", type=int, default=8765)
    wk.add_argument("--interval", type=float, default=30.0)
    wk.add_argument("--dashboard-url", default=None)
    wk.add_argument("--env-file", default=None)
    wk.set_defaults(func=cmd_worker)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    return int(args.func(args, extra) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
