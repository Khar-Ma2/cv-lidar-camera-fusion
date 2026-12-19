"""Serve the offline demonstration UI and run real inference in a separate process."""

import argparse
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


class Demo:
    def __init__(self, bundle):
        self.bundle = bundle.resolve()
        self.lock = threading.Lock()
        self.state = {"status": "idle", "label": "Готово до запуску", "completed": 0, "events": []}

    def run(self):
        with self.lock:
            if self.state["status"] == "running":
                return False
            output = self.bundle / "demo-output" / time.strftime("run-%Y%m%d-%H%M%S")
            self.state = {
                "status": "running",
                "label": "Перевірка вхідних даних",
                "completed": 0,
                "events": [],
                "output": str(output),
            }
        threading.Thread(target=self.worker, args=(output,), daemon=True).start()
        return True

    def worker(self, output):
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("run_submission_demo.py")),
            "--bundle",
            str(self.bundle),
            "--output",
            str(output),
        ]
        log_path = self.bundle / "recording" / "inference.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with (
                log_path.open("w") as log,
                subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                ) as process,
            ):
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        event = {"label": line.strip()}
                    with self.lock:
                        self.state["events"] = (self.state["events"] + [event["label"]])[-12:]
                        self.state["label"] = event["label"]
                        if "completed" in event:
                            self.state["completed"] = event["completed"]
                code = process.wait()
            with self.lock:
                if code == 0:
                    self.state.update(
                        status="ready",
                        label="Результати готові",
                        completed=6,
                        summary=json.loads((output / "summary.json").read_text()),
                    )
                else:
                    self.state.update(status="error", label=f"Помилка обробки, код {code}")
        except Exception as error:
            with self.lock:
                self.state.update(status="error", label=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("outputs/submission"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    demo = Demo(args.bundle)
    web = Path(__file__).resolve().parents[1] / "src/fusion3d/web"

    class Handler(BaseHTTPRequestHandler):
        def json(self, value, status=200):
            payload = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/state":
                with demo.lock:
                    self.json(demo.state)
                return
            if path == "/api/input":
                self.json(json.loads((demo.bundle / "data/demo.json").read_text()))
                return
            if path == "/api/metrics":
                self.json(
                    json.loads((demo.bundle / "report/evidence/test-checks.json").read_text())
                )
                return
            if path == "/":
                file = web / "index.html"
            elif path == "/web/app.js":
                file = web / "app.js"
            elif path.startswith("/files/"):
                file = (demo.bundle / unquote(path[7:])).resolve()
                if not file.is_relative_to(demo.bundle):
                    self.send_error(403)
                    return
            else:
                self.send_error(404)
                return
            if not file.is_file():
                self.send_error(404)
                return
            import mimetypes

            payload = file.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type", mimetypes.guess_type(file)[0] or "application/octet-stream"
            )
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if self.path != "/api/run":
                self.send_error(404)
                return
            if self.headers.get("Origin") not in {None, f"http://{self.headers.get('Host')}"}:
                self.send_error(403)
                return
            self.json({"started": demo.run()})

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Демонстрація: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
