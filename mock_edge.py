"""Mock vLLM edge backend for local testing without a GPU."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class MockHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible handler."""

    def do_GET(self):
        """Health probe."""
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        """Return a fake completion response."""
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        body = json.dumps({
            "choices": [{"text": "mock edge response"}],
            "usage": {"completion_tokens": 5},
        })
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    # Usage: python mock_edge.py
    server = HTTPServer(("", 8001), MockHandler)
    print("Mock edge backend running on http://localhost:8001")
    server.serve_forever()
