#!/usr/bin/env python3
"""Record which machine makes a local run (added 2026-12-18).

    .venv/bin/python local/machine_record.py --out runs/local_pipeline/histctl_<model>.machine.json \\
        --llama-server ~/opt/llama.cpp/llama-b12004/llama-server --profile local-qwen3-8b \\
        [--device NAME] [--alias ALIAS] [--server-log FILE --server-log-from N] [--base-url URL]

The numbers of the eight-model study in the paper come from one machine (DEVIATIONS.md, 2026-11-12),
except the 12 calls of the E2 pilot of Qwen2.5-VL 7B. These, the edited-history controls and the
later long sessions were made on a second computer (DEVIATIONS.md, 2026-12-18 to 2026-12-20). A run
made on another machine has to say which one. This writes what can be read without root: the operating
system, the CPU, the memory, the graphics cards as the kernel, nvidia-smi and llama-server see
them, the llama-server build, the profile and the device the server was started with and, if a
server answers on --base-url, what it reports about itself.

Nothing that names the owner is written: no host name, no user name, no serial number or UUID,
and a home directory inside any text becomes "~". Every part is optional: a tool that is not
installed, or a server that does not answer, leaves null and is never an error. The exit code
is 0 unless the file cannot be written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import urllib.request

HOME_RE = re.compile(r"/(?:home|Users)/[^/\s\"':,]+")
# server log lines that say where the model went (device names, offloaded layers, memory)
LOG_RE = re.compile(r"device|offload|vulkan|cuda|vram|layers to gpu", re.I)
CARD_RE = re.compile(r"VGA compatible|3D controller|Display controller")
PROPS_KEYS = ("build_info", "total_slots", "model_alias")


def scrub(value):
    """`value` with every home directory inside its strings replaced by "~"."""
    if isinstance(value, str):
        return HOME_RE.sub("~", value.replace(str(pathlib.Path.home()), "~"))
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    return value


def run(cmd: list[str], timeout: float = 30.0, with_stderr: bool = True) -> str | None:
    """Output of `cmd`, or None if the program is missing, fails to start or prints nothing."""
    if shutil.which(cmd[0]) is None and not pathlib.Path(cmd[0]).is_file():
        return None
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return (p.stdout + (p.stderr if with_stderr else "")).strip() or None


def lines(text: str | None, limit: int | None = None) -> list[str] | None:
    if text is None:
        return None
    out = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    return out[:limit] if limit else out


def cpu() -> str | None:
    try:
        for ln in pathlib.Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if ln.lower().startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def ram_gb() -> float | None:
    try:
        for ln in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                return round(int(ln.split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def os_release() -> str | None:
    try:
        return platform.freedesktop_os_release().get("PRETTY_NAME")
    except (OSError, AttributeError):
        return None


def graphics(drm: pathlib.Path = pathlib.Path("/sys/class/drm")) -> dict:
    """The graphics cards as the kernel sees them (PCI lines, the kernel driver bound to each
    card) and as NVIDIA's own tool reports them, which exists only with NVIDIA's driver."""
    pci = [ln.strip() for ln in (run(["lspci"], with_stderr=False) or "").splitlines() if CARD_RE.search(ln)]
    drivers = []
    for card in sorted(drm.glob("card[0-9]*")):
        if "-" in card.name:                              # a connector, e.g. card0-HDMI-A-1
            continue
        dev = card / "device"
        try:
            vendor, device = (dev / "vendor").read_text().strip(), (dev / "device").read_text().strip()
        except OSError:
            continue
        link = dev / "driver"
        drivers.append({"card": card.name, "pci_id": f"{vendor.removeprefix('0x')}:{device.removeprefix('0x')}",
                        "kernel_driver": link.resolve().name if link.exists() else None})
    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
              with_stderr=False)
    return {"pci": pci or None, "kernel_drivers": drivers or None, "nvidia_smi": lines(smi)}


def llama(server: str | None) -> dict:
    """The llama-server binary: its folder and file name (the folder carries the release tag in
    this project's layout, and the full path could name the user), its version text and the
    devices it can use."""
    if not server:
        return {"binary": None, "version": None, "devices": None}
    p = pathlib.Path(server).expanduser()
    return {"binary": "/".join(p.parts[-2:]), "version": lines(run([str(p), "--version"]), 6),
            "devices": lines(run([str(p), "--list-devices"], with_stderr=False), 20)}


def server_info(base_url: str | None, timeout: float = 5.0) -> dict | None:
    """What a running llama-server says about itself; None if none answers. Only a few named
    fields are kept: the rest of /props holds file paths and the whole chat template."""
    if not base_url:
        return None

    def get(path: str):
        with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=timeout) as r:
            return json.load(r)
    out: dict = {}
    try:
        out["models"] = [m.get("id") for m in get("/v1/models").get("data", [])]
    except Exception:                                     # noqa: BLE001 - optional: no server, or not this API
        pass
    try:
        props = get("/props")
        if isinstance(props, dict):
            out.update({k: props[k] for k in PROPS_KEYS if k in props})
            gen = props.get("default_generation_settings")
            if isinstance(gen, dict) and "n_ctx" in gen:
                out["n_ctx"] = gen["n_ctx"]
    except Exception:                                     # noqa: BLE001 - optional, as above
        pass
    return out or None


def log_lines(path: str | None, start: int = 0, limit: int = 60) -> list[str] | None:
    """Lines of the server log from line `start` on that say where the model was loaded."""
    if not path:
        return None
    try:
        text = pathlib.Path(path).expanduser().read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return [ln.rstrip() for ln in text.splitlines()[max(start, 0):] if LOG_RE.search(ln)][:limit]


def record(args: argparse.Namespace) -> dict:
    return scrub({
        "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "os": platform.platform(), "os_release": os_release(), "python": platform.python_version(),
        "cpu": cpu(), "ram_gb": ram_gb(), "graphics": graphics(),
        "llama_server": llama(args.llama_server),
        "profile": args.profile, "device": args.device or None, "model_alias": args.alias or None,
        "server": server_info(args.base_url),
        "server_log": log_lines(args.server_log, args.server_log_from),
    })


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="JSON file to write (replaced if it exists)")
    ap.add_argument("--llama-server", help="path of the llama-server binary")
    ap.add_argument("--profile", help="profile of local/serve_llamacpp.sh the server was started with")
    ap.add_argument("--device", help="value given to llama-server --device; leave out if none was given")
    ap.add_argument("--alias", help="model alias the server is expected to serve")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434", help="running server to ask; '' asks none")
    ap.add_argument("--server-log", help="server log to quote the device and offload lines from")
    ap.add_argument("--server-log-from", type=int, default=0, help="first line of this start in that log (0-based)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rec = record(args)
    out = pathlib.Path(args.out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as e:
        print(f"machine record: cannot write {out}: {e}", file=sys.stderr)
        return 1
    cards = rec["graphics"]["nvidia_smi"] or rec["graphics"]["pci"] or []
    print(f"machine record: {out} ({len(cards)} graphics card(s) seen, device {rec['device'] or 'not set'})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
