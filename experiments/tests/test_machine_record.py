"""local/machine_record.py: what the record of a run's machine holds, that nothing naming the
owner gets into it, and that every missing tool or server leaves null instead of an error."""
import http.server
import importlib.util
import json
import pathlib
import threading

import pytest

EXPERIMENTS = pathlib.Path(__file__).resolve().parents[1]
KEYS = {"recorded_at", "os", "os_release", "python", "cpu", "ram_gb", "graphics", "llama_server", "profile",
        "device", "model_alias", "server", "server_log"}


@pytest.fixture(scope="module")
def mr():
    spec = importlib.util.spec_from_file_location("machine_record", EXPERIMENTS / "local" / "machine_record.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_llama(folder: pathlib.Path) -> pathlib.Path:
    """A stand-in for llama-server that answers --version (on stderr) and --list-devices."""
    path = folder / "llama-b12004" / "llama-server"
    path.parent.mkdir(parents=True)
    path.write_text("#!/bin/sh\n"
                    "case \"$1\" in\n"
                    "  --version) echo 'version: 12004 (abc1234)' >&2; echo 'built for x86_64-linux-gnu' >&2 ;;\n"
                    "  --list-devices) echo 'load_backend: noise on stderr' >&2; echo 'Available devices:';\n"
                    "    echo '  Vulkan0: Card A (11264 MiB, 11000 MiB free)';\n"
                    "    echo '  Vulkan1: Card B (11264 MiB, 10900 MiB free)' ;;\n"
                    "esac\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture()
def server():
    """A local HTTP server with the two endpoints the record asks a llama-server for."""
    replies = {"/v1/models": {"data": [{"id": "Qwen3-8B-Q4_K_M"}]},
               "/props": {"build_info": "b12004-abc1234", "total_slots": 1,
                          "default_generation_settings": {"n_ctx": 32768, "temperature": 0.6},
                          "model_path": "/home/someone/models/Qwen3-8B-Q4_K_M.gguf", "chat_template": "{{ long }}"}}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):                                  # noqa: N802 - the name http.server calls
            body = json.dumps(replies.get(self.path, {})).encode()
            self.send_response(200 if self.path in replies else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):                      # keep the test output clean
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_record_of_a_run(mr, tmp_path, server, capsys):
    binary = fake_llama(tmp_path)
    log = tmp_path / "server.log"
    log.write_text("an earlier start: using device Vulkan0 and Vulkan1\n"
                   "srv    load_model: loading model '/home/someone/models/Qwen3-8B-Q4_K_M.gguf'\n"
                   "load_tensors: offloaded 37/37 layers to GPU\n"
                   "llama_model_load_from_file_impl: using device Vulkan1 (Card B) - 10900 MiB free\n"
                   "main: server is listening on http://127.0.0.1:11434\n", encoding="utf-8")
    out = tmp_path / "state" / "histctl_m.machine.json"
    assert mr.main(["--out", str(out), "--llama-server", str(binary), "--profile", "local-qwen3-8b",
                    "--device", "Vulkan1", "--alias", "Qwen3-8B-Q4_K_M", "--base-url", server,
                    "--server-log", str(log), "--server-log-from", "1"]) == 0
    assert "device Vulkan1" in capsys.readouterr().out
    text = out.read_text(encoding="utf-8")
    rec = json.loads(text)
    assert set(rec) == KEYS                                # no field for a host or user name
    assert rec["profile"] == "local-qwen3-8b" and rec["device"] == "Vulkan1" and rec["model_alias"] == "Qwen3-8B-Q4_K_M"
    assert rec["llama_server"]["binary"] == "llama-b12004/llama-server"         # not the full path
    assert rec["llama_server"]["version"] == ["version: 12004 (abc1234)", "built for x86_64-linux-gnu"]
    assert rec["llama_server"]["devices"] == ["Available devices:", "  Vulkan0: Card A (11264 MiB, 11000 MiB free)",
                                              "  Vulkan1: Card B (11264 MiB, 10900 MiB free)"]      # stdout only
    assert rec["server"] == {"models": ["Qwen3-8B-Q4_K_M"], "build_info": "b12004-abc1234", "total_slots": 1,
                             "n_ctx": 32768}               # model_path and chat_template are left out
    assert rec["server_log"] == ["load_tensors: offloaded 37/37 layers to GPU",
                                 "llama_model_load_from_file_impl: using device Vulkan1 (Card B) - 10900 MiB free"]
    assert set(rec["graphics"]) == {"pci", "kernel_drivers", "nvidia_smi"}
    assert rec["recorded_at"].endswith("+00:00") and rec["os"] and rec["python"]
    assert "/home/someone" not in text and str(pathlib.Path.home()) not in text and str(tmp_path) not in text


def test_missing_tools_and_server_leave_null(mr, tmp_path):
    out = tmp_path / "m.json"
    assert mr.main(["--out", str(out), "--llama-server", str(tmp_path / "nowhere" / "llama-server"),
                    "--base-url", "http://127.0.0.1:9", "--server-log", str(tmp_path / "no.log")]) == 0
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert set(rec) == KEYS
    assert rec["llama_server"] == {"binary": "nowhere/llama-server", "version": None, "devices": None}
    assert rec["server"] is None and rec["server_log"] is None
    assert rec["profile"] is None and rec["device"] is None and rec["model_alias"] is None
    assert mr.main(["--out", str(out), "--base-url", ""]) == 0                    # nothing given at all
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["llama_server"] == {"binary": None, "version": None, "devices": None} and rec["server"] is None
    blocked = tmp_path / "file"
    blocked.write_text("x", encoding="utf-8")
    assert mr.main(["--out", str(blocked / "m.json"), "--base-url", ""]) == 1     # the one error: it cannot write


def test_scrub_and_helpers(mr, tmp_path):
    home = str(pathlib.Path.home())
    got = mr.scrub({"a": f"{home}/models/x.gguf", "b": ["/home/alice/opt/llama", "/Users/bob/models: ok", 3, None],
                    "c": {"d": "model '/home/carol/m.gguf' loaded", "e": "/usr/lib/x86_64-linux-gnu"}})
    assert got == {"a": "~/models/x.gguf", "b": ["~/opt/llama", "~/models: ok", 3, None],
                   "c": {"d": "model '~/m.gguf' loaded", "e": "/usr/lib/x86_64-linux-gnu"}}
    assert mr.lines(None) is None and mr.lines("a\n\n b \n", 1) == ["a"] and mr.lines("a\n\n b \n") == ["a", " b"]
    assert mr.run(["no-such-program-xyz"]) is None
    assert mr.log_lines(None) is None and mr.log_lines(str(tmp_path / "none.log")) is None
    # the kernel's view of the cards: a card, a connector that is skipped, and a card without a driver
    drm = tmp_path / "drm"
    for name, vendor, device in (("card0", "0x10de", "0x1e07"), ("card1", "0x8086", "0xa7a1")):
        (drm / name / "device").mkdir(parents=True)
        (drm / name / "device" / "vendor").write_text(vendor + "\n")
        (drm / name / "device" / "device").write_text(device + "\n")
    (drm / "card0-HDMI-A-1").mkdir()
    (tmp_path / "drivers" / "nvidia").mkdir(parents=True)
    (drm / "card0" / "device" / "driver").symlink_to(tmp_path / "drivers" / "nvidia")
    assert mr.graphics(drm)["kernel_drivers"] == [
        {"card": "card0", "pci_id": "10de:1e07", "kernel_driver": "nvidia"},
        {"card": "card1", "pci_id": "8086:a7a1", "kernel_driver": None}]
