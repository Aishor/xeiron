#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com
"""
install_report.py -- writes a report of how installing or using XEIRON went, for the user to review.

It needs only Python 3.8+, so it also works when the installation failed. It never sends anything: it writes a Markdown file in
logs/install-reports/ and prints it with a link that opens a pre-filled GitHub issue. Only a person should open that link.

    python scripts/install-report/install_report.py --agent "Claude Code" --task llm --result ok --model Muse-Glimmer-1.5-30B-A2-L
        --problem "setup.bat found no Python 3.14" --fix "set PY_VER=3.12 and ran it again" --measure http://127.0.0.1:8080

--problem and --fix can be repeated and are paired in order. --measure asks the running server for one short answer and times it.
What is collected: docs/install-report.md
"""
import argparse
import getpass
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib import request
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "logs" / "install-reports"
ISSUES = "https://github.com/Aishor/xeiron/issues/new"
MAX_URL = 7000                      # longer links are rejected by GitHub or cut by some browsers
PACKAGES = ("torch", "torchvision", "triton", "triton-windows", "transformers", "diffusers")
PROMPT = "Explain in several paragraphs, without lists, how a river forms from the mountain to the sea."

_SECRETS = (
    (r"\b(?:hf_|gh[pousr]_|github_pat_|sk-)[A-Za-z0-9_-]{8,}", "[token]"),
    (r"(?i)\bbearer\s+\S+", "Bearer [token]"),
    (r"(?i)(api[_-]?key|token|password|secret)(\s*[=:]\s*)\S+", r"\1\2[hidden]"),
    (r"[\w.+-]+@[\w-]+\.[\w.-]+", "[email]"),
    (r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b", "[ip]"),
)
_PATHS = (
    r"(?<![A-Za-z])[A-Za-z]:[\\/]+(?:[^\\/:*?\"<>|\r\n]+[\\/]+)*",
    r"\\\\[^\\/:*?\"<>|\s]+\\(?:[^\\/:*?\"<>|\r\n]+\\)*",
    r"(?<![\w.:/<>])/(?:home|Users|root|mnt|media|opt|srv|data|tmp|var|workspace)/(?:[^/\s\"']+/)*",
)


def clean(text, root=None, home=None, user=None, host=None):
    """Removes paths, user and computer names, e-mails, IP addresses and keys. The file name at the end of a path is kept."""
    text = str(text)
    for place, name in ((root or ROOT, "[repo]"), (home or Path.home(), "[home]")):
        parts = [re.escape(p) for p in re.split(r"[\\/]+", str(place)) if p]
        start = r"[\\/]" if str(place).startswith("/") else ""
        text = re.sub(start + r"[\\/]+".join(parts) + r"(?![\w-])", name, text, flags=re.I)
    for pattern in _PATHS:
        text = re.sub(pattern, "[path]/", text)
    for pattern, new in _SECRETS:
        text = re.sub(pattern, new, text)
    for value, name in ((user or _user(), "[user]"), (host or socket.gethostname(), "[computer]")):
        if value and len(value) > 2:
            text = re.sub(r"(?<!\w)" + re.escape(value) + r"(?!\w)", name, text, flags=re.I)
    return text.strip()


def show(text):
    """clean() plus what GitHub would misread: HTML tags (it hides them) and @name (it notifies that person)."""
    return re.sub(r"(?<!\w)@(?=\w)", "&#64;", re.sub(r"<(?=[A-Za-z/!])", "&lt;", clean(text)))


def _user():
    try:
        return getpass.getuser()
    except Exception:               # no user name in the environment
        return ""


def _run(command, seconds=20):
    try:
        r = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=seconds, stdin=subprocess.DEVNULL)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def gpus():
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    rows = [[x.strip() for x in line.split(",")] for line in out.splitlines()]
    return [f"{n} ({float(m) / 1024:.0f} GB, driver {d})" if m.replace(".", "").isdigit() else f"{n} (driver {d})"
            for n, m, d in (r for r in rows if len(r) == 3)]


def packages():
    """Python and package versions of the project's own environment, without importing them (no GPU use)."""
    python = next((p for p in (ROOT / ".venv/Scripts/python.exe", ROOT / ".venv/bin/python", ROOT / ".venv-linux/bin/python") if p.exists()), None)
    if python is None:
        return "no .venv"
    code = ("import sys, importlib.metadata as m\nr = ['Python ' + sys.version.split()[0]]\n"
            f"for p in {PACKAGES!r}:\n    try: r.append(p + ' ' + m.version(p))\n    except m.PackageNotFoundError: pass\nprint(', '.join(r))")
    return _run([str(python), "-I", "-c", code]) or ".venv exists but its Python does not start"


def version():
    try:
        v = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    except OSError:
        v = None
    commit = _run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"])
    changed = _run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"])
    return " ".join(x for x in (v.group(1) if v else "unknown", commit, "(with local changes)" if changed else "") if x)


def measure(url, seconds=300):
    """One 200-token answer from the local server: time to first token, writing speed and highest VRAM use of the card meanwhile."""
    url, headers = url.rstrip("/"), {"Content-Type": "application/json"}
    if os.environ.get("XEIRON_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["XEIRON_API_KEY"]
    with request.urlopen(request.Request(url + "/health", headers=headers), timeout=10) as r:
        loaded = json.load(r).get("models_loaded") or []
    if not loaded:
        raise RuntimeError("the server has no model loaded")
    card, peak, stop = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0", [0.0], threading.Event()

    def watch():
        while not stop.is_set():
            used = _run(["nvidia-smi", "-i", card, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], 5)
            if used.isdigit():
                peak[0] = max(peak[0], int(used) / 1024)
            stop.wait(0.5)

    body = {"model": loaded[0], "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 200, "stream": True,
            "stream_options": {"include_usage": True}}
    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    start, first, tokens = time.perf_counter(), None, 0
    try:
        with request.urlopen(request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers), timeout=seconds) as r:
            for line in r:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                d = json.loads(line[5:])
                delta = (d.get("choices") or [{}])[0].get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = time.perf_counter()
                tokens = (d.get("usage") or {}).get("completion_tokens") or tokens
        end = time.perf_counter()
    finally:
        stop.set()
        thread.join(6)
    if first is None or tokens < 2 or end <= first:
        raise RuntimeError("the server gave no usable answer")
    vram = f", {peak[0]:.1f} GB of VRAM in use on the card" if peak[0] else ""
    return loaded[0], f"{(tokens - 1) / (end - first):.1f} tokens/s writing, first token in {first - start:.2f} s{vram} (one short answer, {tokens} tokens)"


def build(a, measured=""):
    rows = [("Task", a.task), ("Result", a.result), ("Failed step", a.step), ("Model", a.model), ("Measured", measured), ("Speed", a.speed),
            ("Peak VRAM", a.vram), ("GPU", "; ".join(gpus()) or "no NVIDIA GPU found"), ("System", f"{platform.system()} {platform.release()}"),
            ("Environment", packages()), ("XEIRON", version()), ("Written by", a.agent)]
    text = ["| | |", "|---|---|"] + ["| {} | {} |".format(k, show(v).replace("|", "/").replace("\n", " ")) for k, v in rows if v]
    if a.problem:
        text += ["", "### Problems and fixes", ""]
        for i, p in enumerate(a.problem):
            fix = show(a.fix[i]) if i < len(a.fix) else "not solved"
            text += [f"{i + 1}. **Problem:** " + show(p).replace("\n", "\n   "), "   **Fix:** " + fix.replace("\n", "\n   ")]
    if a.notes:
        text += ["", "### Notes", "", show(a.notes)]
    return "\n".join(text) + "\n"


def issue_link(a, text):
    title = clean(f"[Report] {a.task}: {a.result}" + (f", {a.model}" if a.model else ""))
    link = ISSUES + "?" + urlencode({"title": title, "body": text})
    return (link, True) if len(link) <= MAX_URL else (ISSUES + "?" + urlencode({"title": title}), False)


def main(argv=None):
    p = argparse.ArgumentParser(description="Writes an installation report for the user to review. It sends nothing.")
    p.add_argument("--task", required=True, choices=("install", "llm", "image", "comfyui", "mcp", "forge", "other"))
    p.add_argument("--result", required=True, choices=("ok", "partial", "failed"))
    p.add_argument("--agent", default="", help="assistant that did the work, or 'by hand'")
    p.add_argument("--model", default="", help="model and variant used")
    p.add_argument("--step", default="", help="step that failed")
    p.add_argument("--problem", action="append", default=[], help="what went wrong; can be repeated")
    p.add_argument("--fix", action="append", default=[], help="command or change that solved the problem in the same position")
    p.add_argument("--speed", default="", help="speed you measured, with its unit (s/image, tokens/s)")
    p.add_argument("--vram", default="", help="peak VRAM you measured")
    p.add_argument("--notes", default="", help="anything unclear in the documentation, or not tested")
    p.add_argument("--measure", metavar="URL", default="", help="time one answer of the running local server")
    a = p.parse_args(argv)
    if len(a.fix) > len(a.problem):
        p.error("there are more --fix than --problem")
    measured = ""
    if a.measure:
        if not re.match(r"http://(127\.0\.0\.1|localhost)(:\d+)?/?$", a.measure):
            p.error("--measure only accepts a server on this computer, such as http://127.0.0.1:8080")
        try:
            name, measured = measure(a.measure)
            a.model = a.model or name
        except (OSError, ValueError, RuntimeError) as e:
            print(f"[WARN] Could not measure: {clean(e)}", file=sys.stderr)
    text = build(a, measured)
    FOLDER.mkdir(parents=True, exist_ok=True)
    file = FOLDER / f"report_{datetime.now():%Y%m%d_%H%M%S}.md"
    file.write_text(text, encoding="utf-8")
    link, whole = issue_link(a, text)
    print(text)
    print(f"Saved in {file.relative_to(ROOT).as_posix()}. Nothing has been sent.")
    print("If you want to share it, read it first and open this link yourself (GitHub receives the text when you open it; it is public when you submit it):"
          if whole else "The report is too long for a link. To share it, read it first, open this link yourself and paste the file:")
    print(link)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
