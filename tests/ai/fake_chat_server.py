"""A stand-in for a chat server and the weather services, for tests/ai/test_hybrid_chat.mojo.

    python3 tests/ai/fake_chat_server.py PORT

OpenAI-compatible streamed chat (POST /v1/chat/completions), chosen by the last user message:
- « météo »: « Je regarde. », then a get_weather call; once the request carries the tool's result,
  « Résultat : <the result's first 60 characters> ».
- « slow-tool »: a get_time_and_place call begun at once, finished 1.5 s later (no text before it).
- « lieu »: a remember_place call (place « dans le bureau, à Lyon », town « Lyon »), then the result echoed.
- anything else, with tool results in the history: « Vu : <n> résultat(s) ; puis « <the last assistant words> ». »
- anything else: « Bonjour. »
GET /v1/forecast and /v1/search: Open-Meteo answers captured on 2026-12-04 (Lyon).
"""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FORECAST = {"latitude": 45.755, "longitude": 4.853, "utc_offset_seconds": 3600, "timezone": "Europe/Paris",
            "current": {"time": "2026-12-04T17:00", "temperature_2m": 8.5, "apparent_temperature": 5.9,
                        "weather_code": 2, "wind_speed_10m": 6.5},
            "daily": {"time": ["2026-12-04", "2026-12-05", "2026-12-06"], "weather_code": [51, 3, 61],
                      "temperature_2m_max": [9.2, 6.2, 4.0], "temperature_2m_min": [5.0, 3.4, 1.5],
                      "precipitation_probability_max": [3, 0, 80]}}
GEO = {"results": [{"name": "Lyon", "latitude": 45.74906, "longitude": 4.84789, "timezone": "Europe/Paris",
                    "country": "France"}]}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._json(FORECAST if self.path.startswith("/v1/forecast") else GEO)

    def _ev(self, delta, finish=None):
        ch = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "model": "fake"}
        b = ("data: " + json.dumps(ch) + "\n\n").encode()
        self.wfile.write(b"%x\r\n" % len(b) + b + b"\r\n")
        self.wfile.flush()

    def _call(self, name, args):
        return {"tool_calls": [{"index": 0, "id": "call_" + name, "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = req["messages"]
        users = [m for m in msgs if m["role"] == "user"]
        last = users[-1]["content"] if users else ""
        results = [m["content"] for m in msgs if m["role"] == "tool"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if msgs[-1]["role"] == "tool":
            self._ev({"content": "Résultat : " + results[-1][:60]})
            self._ev({}, "stop")
        elif "météo" in last:
            self._ev({"content": "Je regarde."})
            self._ev(self._call("get_weather", {"day": "today"}))
            self._ev({}, "tool_calls")
        elif "slow-tool" in last:
            self._ev(self._call("get_time_and_place", {}))
            time.sleep(1.5)
            self._ev({}, "tool_calls")
        elif "lieu" in last:
            self._ev(self._call("remember_place", {"place": "dans le bureau, à Lyon", "town": "Lyon"}))
            self._ev({}, "tool_calls")
        elif results:
            last_a = [m for m in msgs if m["role"] == "assistant"][-1]["content"]
            self._ev({"content": "Vu : " + str(len(results)) + " résultat(s) ; puis « " + last_a + " »."})
            self._ev({}, "stop")
        else:
            self._ev({"content": "Bonjour."})
            self._ev({}, "stop")
        b = b"data: [DONE]\n\n"
        self.wfile.write(b"%x\r\n" % len(b) + b + b"\r\n0\r\n\r\n")
        self.wfile.flush()


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H)
    srv.timeout = 1
    t_end = time.time() + 40
    while time.time() < t_end:
        srv.handle_request()
