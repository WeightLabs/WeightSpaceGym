"""Isolated Python execution sandbox for WeightSpaceGym rollouts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .base import BaseWSPFamily
from .types import Submission, TaskSpec


@dataclass
class SandboxRunResult:
    submission: Submission | None
    exec_ok: bool
    format_ok: bool
    stdout: str
    stderr: str
    wall_ms: float


def materialize_workspace(spec: TaskSpec, workdir: Path) -> None:
    """Write ONLY agent-visible TaskSpec files into workdir (never HiddenOracle)."""
    for filename, payload in spec.workspace_files.items():
        dest = workdir / filename
        if filename.endswith(".npz"):
            np.savez(dest, **{k: np.asarray(v) for k, v in payload.items()})
        elif filename.endswith(".json"):
            dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            dest.write_text(str(payload), encoding="utf-8")


def read_submission_from_dir(workdir: Path) -> tuple[Submission | None, bool]:
    """Parse submission.json and optional edited_weights.npz from a sandbox directory."""
    sub_path = workdir / "submission.json"
    if not sub_path.exists():
        return None, False
    try:
        raw = json.loads(sub_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None, False
    except Exception:
        return None, False

    weights: dict[str, np.ndarray] = {}
    w_path = workdir / "edited_weights.npz"
    if w_path.exists():
        try:
            with np.load(w_path, allow_pickle=False) as z:
                for k in z.files:
                    weights[k] = np.array(z[k])
        except Exception:
            return None, False

    try:
        return BaseWSPFamily.submission_from_dict(raw, weights=weights), True
    except Exception:
        return None, False


class EpisodeSandbox:
    """Persistent temporary workspace allowing multi-turn tool calls on one TaskSpec."""

    def __init__(self, spec: TaskSpec, timeout_s: float = 15.0) -> None:
        self.spec = spec
        self.timeout_s = timeout_s
        self._tmp = tempfile.TemporaryDirectory(prefix="weightspacegym_")
        self.workdir = Path(self._tmp.name)
        materialize_workspace(spec, self.workdir)

    def run_code(self, code: str) -> SandboxRunResult:
        script = self.workdir / "_agent_step.py"
        script.write_text(code, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HOME": str(self.workdir),
        }
        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=str(self.workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            exec_ok = proc.returncode == 0
            stdout = proc.stdout[:8000]
            stderr = proc.stderr[:4000]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exec_ok = False
            stdout = (exc.stdout or "")[:8000] if isinstance(exc.stdout, str) else ""
            stderr = f"Sandbox timeout ({self.timeout_s}s) exceeded."
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sub, format_ok = read_submission_from_dir(self.workdir)
        return SandboxRunResult(
            submission=sub,
            exec_ok=exec_ok and not timed_out,
            format_ok=format_ok,
            stdout=stdout,
            stderr=stderr,
            wall_ms=wall_ms,
        )

    def finalize(self) -> tuple[Submission | None, bool]:
        return read_submission_from_dir(self.workdir)

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "EpisodeSandbox":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def run_python_in_sandbox(spec: TaskSpec, code: str, timeout_s: float = 15.0) -> SandboxRunResult:
    """Single-shot isolated sandbox evaluation for a TaskSpec."""
    with EpisodeSandbox(spec, timeout_s=timeout_s) as sb:
        return sb.run_code(code)
