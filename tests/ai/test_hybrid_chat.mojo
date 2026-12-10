"""`HybridChat`: the hosted model first, the local one when it cannot answer.

    pixi run mojo run -I . tests/ai/test_hybrid_chat.mojo      (CPU, no network, no key, a few seconds)

What this pins, with a stand-in local model and no real hosted one:

1. `off`: every request is the local model's, and `answered_by` says the hosted one is off.
2. A hosted server that refuses the connection: the SAME request (messages, system) goes to the local
   model at once, its reply is the answer, and `answered_by` says the hosted call failed.
3. A hosted server that accepts and never answers: the local model answers after `wait_s`, not before.
4. `set_reply_limits` reaches the local model only (the hosted one keeps its own cap and no template
   arguments); `prepare` reaches the local model; `cancel` ends a local request.
5. Tools (`HeadTools`, against `tests/ai/fake_chat_server.py`, a stand-in for the chat server and
   Open-Meteo): `remember_place` writes `place.json` with the town's coordinates; `get_weather` runs
   between two requests, the second carries its result, and the reply streams both rounds' text as one;
   the next turn's request gets the tool call and its result back before the reply's words.
6. A tool call begun before the wait is over keeps the hosted model's turn (no local reply).
7. The local model gets the facts it is asked for (`offline_facts`), only those.
8. `HeadTools` pieces: the weekday, the place file, the weather text, the URL encoding.

A hosted model that does answer is the head demo's replay, on the Orin, with a key.
"""

from std.sys import exit
from std.time import perf_counter_ns, sleep

from noeira.ai.chat import ChatMessage, ChatResponse, ChatService, ToolSpec
from noeira.ai.hybrid_chat import HybridChat, CLOUD_MAX_TOKENS
from noeira.brain.head_tools import (
    HeadTools, RobotPlace, load_place, save_place, local_time_text, weather_text, _url_word,
)
from noeira.io.json import parse_json
from noeira.io.proc import Pipe
from std.os import makedirs
from std.os.path import exists


def check(mut fails: Int, ok: Bool, what: String):
    if ok:
        print("  ok  :", what)
    else:
        print("  FAIL:", what)
        fails += 1


struct EchoChat(Movable, ChatService):
    """Answers « local: <last message> » after `polls` polls; records what it was given."""

    var polls: Int
    var wait: Int
    var started: Int
    var cancelled: Int
    var last: String
    var system: String
    var limit: Int
    var prepared: String

    def __init__(out self):
        self.polls = 3
        self.wait = 0
        self.started = 0
        self.cancelled = 0
        self.last = String("")
        self.system = String("")
        self.limit = 0
        self.prepared = String("")

    @staticmethod
    def from_spec(spec: String) raises -> Self:
        if spec != "echo":
            raise Error("test: local spec '" + spec + "'")
        return Self()

    def set_reply_limits(mut self, max_tokens: Int) raises:
        self.limit = max_tokens

    def loading(self) -> Bool:
        return False

    def warm_up(mut self):
        pass

    def prepare(mut self, system: String) raises:
        self.prepared = system

    def start(
        mut self,
        ref messages: List[ChatMessage],
        system: String = String(""),
        tools: List[ToolSpec] = List[ToolSpec](),
        stream: Bool = True,
    ) raises:
        self.started += 1
        self.wait = self.polls
        self.last = messages[len(messages) - 1].text
        self.system = system

    def poll(mut self, timeout_ms: Int = 0) raises -> String:
        self.wait -= 1
        if self.wait == 0:
            return String("local: ") + self.last
        return String("")

    def done(self) -> Bool:
        return self.wait <= 0

    def result(mut self) raises -> ChatResponse:
        var r = ChatResponse()
        r.text = String("local: ") + self.last
        r.model = String("echo")
        return r^

    def cancel(mut self) raises:
        self.cancelled += 1
        self.wait = 0


def run2(mut llm: HybridChat[EchoChat, HeadTools], text: String, max_s: Float64) raises -> Tuple[String, String]:
    """One request with the head's tools; (the streamed text, the reply's text)."""
    var msgs = List[ChatMessage]()
    msgs.append(ChatMessage.user(text))
    llm.start(msgs, String("You are a robot head."))
    var t0 = perf_counter_ns()
    var streamed = String("")
    while Float64(perf_counter_ns() - t0) / 1e9 < max_s:
        streamed += llm.poll()
        if llm.done():
            var r = llm.result()
            return (streamed^, r.text.copy())
        sleep(0.01)
    return (streamed^, String(""))


def run(mut llm: HybridChat[EchoChat], text: String, max_s: Float64) raises -> String:
    """One request; the reply's text, "" when it did not finish within `max_s`."""
    var msgs = List[ChatMessage]()
    msgs.append(ChatMessage.user(String("Bonjour.")))
    msgs.append(ChatMessage.assistant(String("Salut !")))
    msgs.append(ChatMessage.user(text))
    llm.start(msgs, String("You are a robot head."))
    var t0 = perf_counter_ns()
    var streamed = String("")
    while Float64(perf_counter_ns() - t0) / 1e9 < max_s:
        streamed += llm.poll()
        if llm.done():
            var r = llm.result()
            return r.text.copy()
        sleep(0.01)
    return String("")


def main() raises:
    var fails = 0

    print("1. the hosted model off")
    var off = HybridChat[EchoChat].from_spec(String("off|echo"))
    var a1 = run(off, String("Ça va ?"), 2.0)
    check(fails, a1 == "local: Ça va ?" and off.local.system == "You are a robot head.",
          "the local model answers the same request: " + a1)
    check(fails, off.answered_by().find("off") >= 0, "and says the hosted one is off: " + off.answered_by())

    print("2. a hosted server that refuses the connection")
    var refused = HybridChat[EchoChat].from_spec(String("http://127.0.0.1:9/v1:test-model|echo|1.5"))
    var t2 = perf_counter_ns()
    var a2 = run(refused, String("Raconte une blague."), 5.0)
    var s2 = Float64(perf_counter_ns() - t2) / 1e9
    check(fails, a2 == "local: Raconte une blague.", "the local model answers it: " + a2)
    check(fails, s2 < 1.4, "at once, not after the wait: " + String(round(s2, 2)) + " s")
    check(fails, refused.answered_by().startswith("local: the hosted model failed"),
          "and says the hosted call failed: " + refused.answered_by())

    print("3. a hosted server that accepts and never answers")
    var port = 18000 + Int(perf_counter_ns() % 1000)
    var srv = Pipe(String("exec timeout 8 python3 -c \"import socket,time;s=socket.socket();")
                   + String("s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',")
                   + String(port) + String("));s.listen(4);c=[s.accept() for _ in range(3)];time.sleep(30)\""))
    sleep(0.5)
    var silent = HybridChat[EchoChat].from_spec(String("http://127.0.0.1:") + String(port) + String("/v1:test-model|echo|1.0"))
    var t3 = perf_counter_ns()
    var a3 = run(silent, String("Et toi ?"), 6.0)
    var s3 = Float64(perf_counter_ns() - t3) / 1e9
    check(fails, a3 == "local: Et toi ?", "the local model answers: " + a3)
    check(fails, s3 >= 1.0 and s3 < 2.5, "after the 1.0 s wait: " + String(round(s3, 2)) + " s")
    check(fails, silent.answered_by().find("no text after 1.0 s") >= 0, "and says why: " + silent.answered_by())
    _ = srv^

    print("4. what reaches which model")
    var h = HybridChat[EchoChat].from_spec(String("http://127.0.0.1:9/v1:test-model|echo"))
    h.set_reply_limits(120)
    h.prepare(String("system now"))
    check(fails, h.local.limit == 120 and h.local.prepared == "system now", "the limit and the prompt reach the local model")
    check(fails, Bool(h.cloud) and h.cloud.value().max_tokens == CLOUD_MAX_TOKENS and h.cloud.value().effort == "low"
          and h.cloud.value().retries == 0, "the hosted one keeps its cap, effort low, no retry")
    var body = h.cloud.value().request_body(List[ChatMessage](), String("s"))
    check(fails, body.find("chat_template_kwargs") < 0, "and gets no template arguments")
    var msgs = List[ChatMessage]()
    msgs.append(ChatMessage.user(String("x")))
    h.start(msgs, String("s"))
    for _ in range(100):             # refused within ~10 ms: then the local model's
        _ = h.poll()
        if h.local.started == 1:
            break
        sleep(0.005)
    h.cancel()
    check(fails, h.local.cancelled == 1, "cancel ends the local request")

    print("5. tools between two requests")
    var p5 = 18000 + Int((perf_counter_ns() // 7) % 1000) + 1000
    var fake = Pipe(String("exec timeout 40 python3 tests/ai/fake_chat_server.py ") + String(p5))
    sleep(1.0)
    var dir = String("/tmp/noe_hybrid_test_") + String(perf_counter_ns() % 1000000)
    makedirs(dir, exist_ok=True)
    var base = String("http://127.0.0.1:") + String(p5) + String("/v1")
    var tl = HybridChat[EchoChat, HeadTools].from_spec(base + String(":fake|echo|1.0|||") + dir)
    tl.tools.weather_url = base + String("/forecast")
    tl.tools.geo_url = base + String("/search")
    var r5 = run2(tl, String("Retiens ton lieu."), 8.0)
    check(fails, r5[1].startswith("Résultat : Remembered: you are dans le bureau, à Lyon"), "remember_place answered: " + r5[1])
    var pl = load_place(dir)
    check(fails, pl.town == "Lyon" and pl.located and abs(pl.lat - 45.749) < 0.01 and pl.timezone == "Europe/Paris",
          "place.json holds the town and its coordinates: " + pl.town + " " + String(pl.lat))
    check(fails, tl.answered_by().find("remember_place") >= 0, "answered_by names the tool: " + tl.answered_by())
    var w5 = run2(tl, String("Quelle est la météo ?"), 8.0)
    check(fails, w5[1].startswith("Je regarde. Résultat : Weather at Lyon, today: now "), "the weather reply: " + w5[1])
    check(fails, w5[0] == w5[1], "streamed as one reply, both rounds")
    check(fails, tl.answered_by().find("get_weather") >= 0 and tl.answered_by().startswith("cloud"),
          "from the hosted model, with its tool: " + tl.answered_by())

    # the next turn's history: the reply as said, capped after its first round's words + the result's start
    var h5 = List[ChatMessage]()
    h5.append(ChatMessage.user(String("Quelle est la météo ?")))
    h5.append(ChatMessage.assistant(String("Je regarde. Résultat : Weather at Lyon")))
    h5.append(ChatMessage.user(String("Et alors ?")))
    tl.start(h5, String("s"))
    var t5 = perf_counter_ns()
    var v5 = String("")
    while Float64(perf_counter_ns() - t5) / 1e9 < 5.0:
        _ = tl.poll()
        if tl.done():
            v5 = tl.result().text.copy()
            break
        sleep(0.01)
    check(fails, v5 == "Vu : 1 résultat(s) ; puis « Résultat : Weather at Lyon ».",
          "the next turn gets the tool call and its result back, before the words said after it: " + v5)
    var h5b = List[ChatMessage]()
    h5b.append(ChatMessage.user(String("Quelle est la météo ?")))
    h5b.append(ChatMessage.assistant(String("Je regarde.")))
    h5b.append(ChatMessage.user(String("Et alors ?")))
    tl.start(h5b, String("s"))
    t5 = perf_counter_ns()
    v5 = String("")
    while Float64(perf_counter_ns() - t5) / 1e9 < 5.0:
        _ = tl.poll()
        if tl.done():
            v5 = tl.result().text.copy()
            break
        sleep(0.01)
    check(fails, v5 == "Bonjour.", "a reply cut before its result was said gets no trace: " + v5)

    print("6. a tool call begun in time keeps the hosted model's turn")
    var t6 = perf_counter_ns()
    var s6 = run2(tl, String("slow-tool"), 8.0)
    var e6 = Float64(perf_counter_ns() - t6) / 1e9
    check(fails, s6[1].startswith("Résultat : It is ") and tl.local.started == 0,
          "the hosted model answered after its 1.5 s tool call, past the 1.0 s wait: " + s6[1] + " (" + String(round(e6, 2)) + " s)")
    _ = fake^

    print("7. the local model gets the facts it is asked for")
    var lf = HybridChat[EchoChat, HeadTools].from_spec(String("http://127.0.0.1:9/v1:test-model|echo|1.0|||") + dir)
    var m7 = List[ChatMessage]()
    m7.append(ChatMessage.user(String("Quelle heure est-il ?")))
    lf.start(m7, String("SYS"))
    for _ in range(100):
        _ = lf.poll()
        if lf.local.started == 1:
            break
        sleep(0.005)
    check(fails, lf.local.system.startswith("SYS\n\nFacts you were asked about:\n- It is ")
          and lf.local.system.find("weather") < 0 and lf.local.system.find("You are") < 0,
          "the time, and only the time: " + lf.local.system.replace("\n", " | "))
    lf.cancel()
    var none7 = lf.tools.offline_facts(String("Ça va ?"))
    var w7 = lf.tools.offline_facts(String("Quel temps fait-il demain ?"))
    var p7 = lf.tools.offline_facts(String("Tu es où ?"))
    check(fails, none7 == "", "nothing for « Ça va ? »")
    check(fails, w7.find("no internet") >= 0 and w7.find("It is") < 0, "the weather: none now: " + w7.replace("\n", " | "))
    check(fails, p7.find("You are dans le bureau, à Lyon") >= 0, "the place: " + p7.replace("\n", " | "))

    print("8. the pieces")
    check(fails, local_time_text(0).find("1970") >= 0 or local_time_text(0).find("1969") >= 0, "the epoch's year: " + local_time_text(0))
    check(fails, local_time_text(86400 * 3 + 43200).startswith("Sunday 4 January 1970"), "a known Sunday: " + local_time_text(86400 * 3 + 43200))
    var fj = String('{"current": {"temperature_2m": 8.5, "apparent_temperature": 5.9, "weather_code": 2, "wind_speed_10m": 6.5},'
                    + ' "daily": {"weather_code": [51, 3, 61], "temperature_2m_max": [9.2, 6.2, 4.0], "temperature_2m_min": [5.0, 3.4, 1.5],'
                    + ' "precipitation_probability_max": [3, 0, 80]}}')
    var fb = List[UInt8]()
    for b in fj.as_bytes():
        fb.append(b)
    var fd = parse_json(fb^)
    var wt2 = weather_text(fd, 2, String("Lyon"))
    check(fails, wt2 == "Weather at Lyon, the day after tomorrow: rain, from 2 °C to 4 °C, chance of rain 80 %.", wt2)
    check(fails, _url_word(String("Saint-Étienne")) == "Saint-%C3%89tienne", "url word: " + _url_word(String("Saint-Étienne")))
    var q = RobotPlace()
    q.said = String("au salon")
    q.town = String("Paris")
    save_place(dir, q)
    var q2 = load_place(dir)
    check(fails, q2.said == "au salon" and q2.town == "Paris" and not q2.located and q2.text() == "au salon (town: Paris)",
          "a place with no coordinates round-trips: " + q2.text())
    check(fails, not load_place(dir + "/nothing").known(), "no file: an unknown place")

    print("ALL PASS" if fails == 0 else String(fails) + " FAILED")
    if fails != 0:
        exit(1)
