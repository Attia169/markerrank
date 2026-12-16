#!/usr/bin/env python3
"""
runlog.py -- make every run record itself, so the folder is the evidence.

Put this file in  ~/paper/scripts/  and start each analysis script with:

    from runlog import start_run, finish_run, log

    run = start_run("baseline-ablation", config={"pca": 100, "scaled": True})
    log(run, "loaded 151,262 pairs")
    ...
    (run.dir / "metrics.csv").write_text(csv_text)
    finish_run(run, "ok", "4 factors x 2 models, 24 configurations")

What start_run does, before your code runs:

  * allocates the next free run folder,  runs/R007_2026-10-06_baseline-ablation/
  * refuses to reuse one that exists, so nothing is ever overwritten
  * writes cmd.txt   the exact command line
            env.txt   python, platform, package versions, GPU
            config.json  the parameters you passed
  * adds a row to MANIFEST.md marked "running"

finish_run stamps the end time, the duration and the status, and updates that row.

Nothing here deletes anything, ever.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get("PAPER_ROOT", Path.home() / "paper"))
PKGS = ("numpy", "pandas", "scipy", "sklearn", "torch", "rdkit",
        "torch_geometric", "matplotlib")


@dataclass
class Run:
    id: str
    name: str
    dir: Path
    root: Path
    started: float = field(default_factory=time.time)


def _env_text() -> str:
    out = [f"when      {datetime.now().isoformat(timespec='seconds')}",
           f"host      {platform.node()}",
           f"platform  {platform.platform()}",
           f"python    {sys.version.split()[0]}  ({sys.executable})",
           f"cwd       {os.getcwd()}",
           ""]
    out.append("packages")
    for p in PKGS:
        try:
            m = __import__(p)
            out.append(f"  {p:<18}{getattr(m, '__version__', '?')}")
        except Exception:
            out.append(f"  {p:<18}-")
    out.append("")
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        out.append("gpu       " + (gpu.stdout.strip() or "none reported"))
    except Exception:
        out.append("gpu       nvidia-smi not available")
    try:
        g = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if g.returncode == 0:
            out.append("git       " + g.stdout.strip())
    except Exception:
        pass
    return "\n".join(out) + "\n"


def _next_id(runs_dir: Path) -> str:
    n = 0
    for d in runs_dir.iterdir() if runs_dir.exists() else []:
        if d.is_dir() and d.name.startswith("R") and d.name[1:4].isdigit():
            n = max(n, int(d.name[1:4]))
    return f"R{n+1:03d}"


def _manifest_row(root: Path, rid: str, name: str, status: str,
                  started: str, ended: str = "", note: str = "") -> None:
    man = root / "MANIFEST.md"
    head = ("| run | name | started | ended | status | note |\n"
            "|---|---|---|---|---|---|\n")
    if not man.exists():
        man.write_text("# Run manifest\n\n"
                       "One row per run. Rows are appended, never removed.\n\n"
                       + head)
    text = man.read_text()
    if head not in text:
        text += "\n" + head
    row = f"| {rid} | {name} | {started} | {ended} | {status} | {note} |\n"
    lines = text.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if ln.startswith(f"| {rid} |"):
            lines[i] = row
            man.write_text("".join(lines))
            return
    man.write_text(text.rstrip("\n") + "\n" + row)


def start_run(name: str, config: dict | None = None,
              root: str | Path | None = None) -> Run:
    root = Path(os.path.expanduser(str(root))) if root else DEFAULT_ROOT
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    rid = _next_id(runs)
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in name).strip("-")
    d = runs / f"{rid}_{datetime.now():%Y-%m-%d}_{slug}"
    if d.exists():
        raise SystemExit(f"run folder already exists: {d}\n"
                         f"nothing was written. Rename or investigate.")
    d.mkdir(parents=True)

    (d / "cmd.txt").write_text(
        " ".join([sys.executable] + sys.argv) + "\n\n"
        f"cwd: {os.getcwd()}\n")
    (d / "env.txt").write_text(_env_text())
    (d / "config.json").write_text(json.dumps(config or {}, indent=2,
                                              default=str) + "\n")
    (d / "log.txt").write_text("")

    started = datetime.now().strftime("%Y-%m-%d %H:%M")
    _manifest_row(root, rid, name, "running", started)

    run = Run(id=rid, name=name, dir=d, root=root)
    log(run, f"run {rid} started: {name}")
    print(f"[runlog] {d}")
    return run


def log(run: Run, msg: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"{stamp}  {msg}"
    with open(run.dir / "log.txt", "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def finish_run(run: Run, status: str = "ok", note: str = "") -> None:
    mins = (time.time() - run.started) / 60.0
    ended = datetime.now().strftime("%Y-%m-%d %H:%M")
    (run.dir / "status.txt").write_text(
        f"status   {status}\nended    {ended}\nminutes  {mins:.1f}\n"
        f"note     {note}\n")
    log(run, f"run {run.id} finished: {status} ({mins:.1f} min)")
    started = datetime.now().strftime("%Y-%m-%d %H:%M")
    man = (run.root / "MANIFEST.md")
    if man.exists():
        for ln in man.read_text().splitlines():
            if ln.startswith(f"| {run.id} |"):
                started = ln.split("|")[3].strip() or started
                break
    _manifest_row(run.root, run.id, run.name, status, started, ended, note)
