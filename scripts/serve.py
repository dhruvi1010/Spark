"""Optional local server for Universal Learning cockpit (live pytest status, README/solution viewer)."""
import argparse
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.status import run_item_check  # noqa: E402
from scripts.validate_curriculum import load  # noqa: E402


class CockpitHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_response(302)
            self.send_header("Location", "/tracker/index.html")
            self.end_headers()
            return

        if parsed.path == "/api/ping":
            self._json({"ok": True})
            return

        if parsed.path == "/api/status":
            st = ROOT / "tracker" / "status.json"
            data = json.loads(st.read_text()) if st.exists() else {}
            self._json(data)
            return

        if parsed.path == "/api/file":
            qs = parse_qs(parsed.query)
            rel = qs.get("path", [""])[0]
            target = (ROOT / rel).resolve()
            if not str(target).startswith(str(ROOT.resolve())) or not target.is_file():
                self._json({"error": "File not found"}, status=404)
                return
            self._json({"path": rel, "content": target.read_text(encoding="utf-8", errors="replace")})
            return

        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/run_check":
            qs = parse_qs(parsed.query)
            item_id = qs.get("id", [""])[0]
            impl = qs.get("impl", ["model"])[0]
            c = load()
            match = next((x for x in c["items"] if x["id"] == item_id), None)
            if not match:
                self._json({"error": "Unknown item"}, status=404)
                return
            res = run_item_check(match, impl=impl)
            st_path = ROOT / "tracker" / "status.json"
            existing = json.loads(st_path.read_text()) if st_path.exists() else {}
            existing[item_id] = res
            st_path.write_text(json.dumps(existing, indent=2))
            self._json(res)
            return
        self._json({"error": "Not found"}, status=404)

    def _json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="Serve Universal Learning cockpit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    handler = partial(CockpitHandler, directory=str(ROOT))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving Universal Learning at http://{args.host}:{args.port}/tracker/index.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
