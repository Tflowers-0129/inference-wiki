"""Exercise client counting and interrupted SSE over an actual loopback connection."""
import argparse
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import ExitStack
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import probe


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if self.path == "/cut":
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if self.path == "/cut":
            self.wfile.write(b"30\r\ndata:")
            self.close_connection = True
            return

        deltas = [("", [11]), ("xy", [12, 13]), ("!", [14])]
        for i, (text, ids) in enumerate(deltas):
            choice = {"index": 0, "text": text, "token_ids": ids,
                      "finish_reason": "length" if i == 2 else None}
            self.frame({"id": self.headers["X-Request-Id"], "choices": [choice]})
        self.frame({"id": self.headers["X-Request-Id"], "choices": [],
                    "usage": {"completion_tokens": body["max_tokens"]}})
        self.wfile.write(b"data: [DONE]\n\n")

    def frame(self, body):
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")

    def log_message(self, *args):
        pass


class ProbeTest(unittest.TestCase):
    def test_delta_grouping_and_interrupted_run(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, TemporaryDirectory() as tmp, ExitStack() as clean:
            thread = Thread(target=server.serve_forever)
            thread.start()
            clean.callback(thread.join)
            clean.callback(server.shutdown)

            base = "http://127.0.0.1:" + str(server.server_port)
            args = argparse.Namespace(endpoint=base + "/complete", count=2, rate=100,
                                      timeout=3, model="loopback", output_tokens=4,
                                      out=Path(tmp) / "off.json")
            self.assertFalse(probe.run(args))
            off = args.out
            args.out = Path(tmp) / "on.json"
            self.assertFalse(probe.run(args))
            report = json.loads(args.out.read_text())
            self.assertEqual(report["requests"][0]["token_ids"], [11, 12, 13, 14])
            self.assertEqual([e["text"] for e in report["requests"][0]["events"]], ["", "xy", "!"])
            self.assertEqual(probe.summarize(report)["pooled_visible_event_gap_count"], 2)
            pair = argparse.Namespace(off=off, on=args.out)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(probe.compare(pair))
                report["requests"][0]["token_ids"][0] = 5
                args.out.write_text(json.dumps(report))
                self.assertTrue(probe.compare(pair))
            args.endpoint = base + "/cut"
            self.assertTrue(probe.run(args))
            self.assertTrue(all("error" in row and "end_ms" in row
                                for row in json.loads(args.out.read_text())["requests"]))


if __name__ == "__main__":
    unittest.main()
