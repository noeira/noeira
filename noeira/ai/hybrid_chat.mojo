# +--------------------------------------------------------------------------+ #
# | A hosted model first, the model in this process when it cannot answer
# +--------------------------------------------------------------------------+ #
"""`HybridChat[LOCAL, TOOLS]`: a reply from a hosted model (`ChatClient`,
Claude by default), which may call `TOOLS`; and from `LOCAL` (a model in this
process, `Lfm3ChatService`) when the hosted one cannot give it in time.

    comptime LLM = HybridChat[Lfm3ChatService, HeadTools]
    var llm = LLM.from_spec("anthropic:claude-haiku-5-5|native+w8a8|1.5|low|disabled|<robot dir>")
    #                        cloud                    | local      |wait|effort|thinking|tools

A `ChatService` like the two it holds, so a caller picks it at build time
(`G1VoiceLoopOf`'s `LLM`, the `llm_spec`). Each request goes to the hosted
model, streamed. If no text has come back `wait_s` after it was sent (1.5 s
by default: no network, a slow answer), or the call fails before its first
text, it is dropped and the SAME request goes to the local model; the reply
says which one answered and why (`answered_by`).

TOOLS. The hosted model is offered `TOOLS.specs()` with every request, and
`TOOLS.cloud_note()` at the end of its system prompt. When its
answer asks for tools, they run here (`ChatTools`: polled, never blocking: a
weather service is a network call), and the request goes again with their
results; its text streams as one reply, whatever it said before the call
(« Je regarde. ») included. At most `MAX_TOOL_ROUNDS` rounds. A tool call that
has begun counts as an answer for the wait (the model is not silent, it is
asking); the wait starts again with the request that carries the results.

⚠ THE CALLER'S CONVERSATION KEEPS THE WORDS, NOT THE TOOL CALLS, SO THEY ARE
KEPT HERE. Haiku, seeing its own « il fait 8 °C » with no tool result before
it, said at the next turn that it had invented it, and a line in its prompt
saying the opposite did not stop it (the head's replays, 2026-12-04). Each
reply that used tools leaves a `ToolTrace` (its calls and their results); a
later request whose history holds that reply (matched on its first bytes: the
said text may be capped or cut) gets them back before it, as the API wants:
user, assistant tool call, tool results, assistant words. Only the hosted
model's requests: the local model never sees a tool. `MAX_TRACES` of them.

THE LOCAL MODEL GETS NO TOOLS (`Lfm3ChatService` serves none) but the facts a
tool would have given, when the sentence asks for them and they need no
network: `TOOLS.offline_facts(sentence)`, appended to its system prompt (the
end of the prompt: its cache keeps the rest).

⚠ A FAILURE AFTER THE FIRST TEXT IS NOT HANDED TO THE LOCAL MODEL: half a
reply has been said already, and the local one would start it again. The
reply ends there, with what had come (`stop_reason` "error").

⚠ NO KEY OR NO NETWORK IS NOT AN ERROR AT START: without `ANTHROPIC_API_KEY`
every request is local, and `cloud_error` says why. A robot must answer
without the internet; the hosted model is the better voice when it can be had.

The local model's settings are not the hosted one's: `set_reply_limits` gives
the local model its token cap, and the hosted one keeps its own
(`CLOUD_MAX_TOKENS`: a Claude model may think before it answers, and those
tokens count). The hosted request asks for `effort` "low" by default: the
latency knob of a spoken reply. The caller caps the reply's sentences and
cancels the rest either way (`G1VoiceLoopOf`'s `reply_sentences`).
"""

from std.time import perf_counter_ns

from .chat import ChatClient, ChatMessage, ChatResponse, ChatService, ToolCall, ToolSpec

comptime CLOUD_MAX_TOKENS: Int = 2048
"""The hosted model's token cap per reply, its thinking included."""
comptime HYBRID_WAIT_S: Float64 = 1.5
"""Default wait for the hosted model's first text before the local one answers."""
comptime MAX_TOOL_ROUNDS: Int = 2
"""Tool rounds in one reply; an answer that asks for more is the end of the reply (its text, or the local
model's when it had none)."""

comptime MAX_TRACES: Int = 8
"""Tool traces kept (the last replies that used tools)."""

comptime _H_NONE: Int = 0
comptime _H_CLOUD: Int = 1
comptime _H_LOCAL: Int = 2


@fieldwise_init
struct ToolTrace(Copyable, Movable):
    """A reply that used tools: what it said (`key`), what it said before its last round (`pre`), and the
    tool turns (assistant calls, results) to put back before it."""

    var key: String
    var pre: String
    var turns: List[ChatMessage]


def _same_start(a: String, b: String, n: Int) -> Bool:
    """The first `min(n, both lengths)` bytes agree, and there are at least 8 of them."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var k = min(n, min(len(x), len(y)))
    if k < 8:
        return False
    for i in range(k):
        if x[i] != y[i]:
            return False
    return True


def with_traces(ref msgs: List[ChatMessage], ref traces: List[ToolTrace]) -> List[ChatMessage]:
    """`msgs` with each traced reply's tool turns put back before it; the reply keeps only the words said
    after them. A reply said only up to its tools' results (capped, cut) is left as it is."""
    var out = List[ChatMessage]()
    for i in range(len(msgs)):
        ref m = msgs[i]
        var done = False
        if m.role == "assistant" and len(m.tool_calls) == 0 and i > 0 and msgs[i - 1].role == "user":
            for j in range(len(traces) - 1, -1, -1):
                ref t = traces[j]
                if not _same_start(m.text, t.key, 48):
                    continue
                var rest = m.text.copy()
                if t.pre != "":
                    if not m.text.startswith(t.pre) or m.text.byte_length() <= t.pre.byte_length():
                        break
                    rest = String(String(m.text[byte=t.pre.byte_length():]).strip())
                    if rest == "":
                        break
                for k in range(len(t.turns)):
                    out.append(t.turns[k].copy())
                out.append(ChatMessage.assistant(rest^))
                done = True
                break
        if not done:
            out.append(m.copy())
    return out^


trait ChatTools(Movable & Deinitable):
    """What a hosted model may call during a reply, run without blocking:
    `begin` one call, `poll` each frame until it is True, then `answer`."""

    @staticmethod
    def from_spec(spec: String) raises -> Self:
        ...

    def specs(self) -> List[ToolSpec]:
        ...

    def begin(mut self, ref call: ToolCall) raises:
        ...

    def poll(mut self) -> Bool:
        """True once the call begun last has its answer (at once for a tool that needs no network)."""
        ...

    def answer(self) -> String:
        ...

    def failed(self) -> Bool:
        """The answer says why the call failed (sent as an error result)."""
        ...

    def cancel(mut self):
        ...

    def offline_facts(mut self, sentence: String) -> String:
        """For the local model: what the tools would answer to `sentence` without a network, as lines to
        append to its system prompt ("" = nothing asked)."""
        ...

    def cloud_note(self) -> String:
        """For the hosted model: how to use the tools, appended to its system prompt ("" = nothing)."""
        ...

    def warm_up(mut self):
        """Open the connections a tool will need, before the loop (blocking; `HybridChat.warm_up`)."""
        pass


struct NoTools(ChatTools):
    """No tool: the hosted model only talks."""

    def __init__(out self):
        pass

    @staticmethod
    def from_spec(spec: String) raises -> Self:
        return Self()

    def specs(self) -> List[ToolSpec]:
        return List[ToolSpec]()

    def begin(mut self, ref call: ToolCall) raises:
        raise Error("no tool '" + call.name + "'")

    def poll(mut self) -> Bool:
        return True

    def answer(self) -> String:
        return String("")

    def failed(self) -> Bool:
        return True

    def cancel(mut self):
        pass

    def offline_facts(mut self, sentence: String) -> String:
        return String("")

    def cloud_note(self) -> String:
        return String("")


struct HybridChat[LOCAL: ChatService, TOOLS: ChatTools = NoTools](ChatService):
    var local: Self.LOCAL
    var tools: Self.TOOLS
    var cloud: Optional[ChatClient]
    """None when it could not be built (no key): every request is local."""
    var cloud_error: String
    """Why there is no hosted model ("" when there is one)."""
    var wait_s: Float64
    var using: Int
    """Who has the request in flight: none, the hosted model, the local one."""
    var t0: Int
    """When the request began."""
    var t_round: Int
    """When the hosted request in flight was sent (the wait counts from here)."""
    var got_first: Bool
    """The hosted model's first text has come: the reply is its own from then on."""
    var round_text: Bool
    """This round's text has begun (a space goes between two rounds' texts)."""
    var broken: String
    """The hosted call failed after its first text: the reply ends with what came."""
    var finished: Bool
    """The hosted reply is complete (`final_*` hold it)."""
    var acc: String
    """The hosted reply's text so far, every round."""
    var why_local: String
    """Why this request went to the local model ("" = it did not)."""
    var by: String
    """Who answers the request in flight, or answered the last one (`answered_by`)."""
    var msgs: List[ChatMessage]
    """The hosted request's messages (`with_traces`); tool rounds are appended after `n_asked`."""
    var plain: List[ChatMessage]
    """The request's messages as the caller gave them (the local model's)."""
    var traces: List[ToolTrace]
    var pre_len: Int
    """Bytes of `acc` before the hosted request in flight (its earlier rounds' words)."""
    var n_asked: Int
    var system: String
    var tools_in: List[ToolSpec]
    var stream: Bool
    var rounds: Int
    var calls: List[ToolCall]
    """The tool calls of the last answer, run one after the other."""
    var k_call: Int
    var t_call: Int
    var in_tools: Bool
    var tool_log: String
    """`get_weather 180 ms, ...`: what ran, for `answered_by`."""
    var final_model: String
    var final_stop: String
    var in_tokens: Int
    var out_tokens: Int
    var first_ms: Float64

    def __init__(out self, var local: Self.LOCAL, var tools: Self.TOOLS, var cloud: Optional[ChatClient],
                 var cloud_error: String, wait_s: Float64):
        self.local = local^
        self.tools = tools^
        self.cloud = cloud^
        self.cloud_error = cloud_error^
        self.wait_s = wait_s
        self.using = _H_NONE
        self.t0 = 0
        self.t_round = 0
        self.got_first = False
        self.round_text = False
        self.broken = String("")
        self.finished = False
        self.acc = String("")
        self.why_local = String("")
        self.by = String("")
        self.msgs = List[ChatMessage]()
        self.plain = List[ChatMessage]()
        self.traces = List[ToolTrace]()
        self.pre_len = 0
        self.n_asked = 0
        self.system = String("")
        self.tools_in = List[ToolSpec]()
        self.stream = True
        self.rounds = 0
        self.calls = List[ToolCall]()
        self.k_call = 0
        self.t_call = 0
        self.in_tools = False
        self.tool_log = String("")
        self.final_model = String("")
        self.final_stop = String("")
        self.in_tokens = 0
        self.out_tokens = 0
        self.first_ms = 0.0

    def __init__(out self, *, deinit move: Self):
        self.local = move.local^
        self.tools = move.tools^
        self.cloud = move.cloud^
        self.cloud_error = move.cloud_error^
        self.wait_s = move.wait_s
        self.using = move.using
        self.t0 = move.t0
        self.t_round = move.t_round
        self.got_first = move.got_first
        self.round_text = move.round_text
        self.broken = move.broken^
        self.finished = move.finished
        self.acc = move.acc^
        self.why_local = move.why_local^
        self.by = move.by^
        self.msgs = move.msgs^
        self.plain = move.plain^
        self.traces = move.traces^
        self.pre_len = move.pre_len
        self.n_asked = move.n_asked
        self.system = move.system^
        self.tools_in = move.tools_in^
        self.stream = move.stream
        self.rounds = move.rounds
        self.calls = move.calls^
        self.k_call = move.k_call
        self.t_call = move.t_call
        self.in_tools = move.in_tools
        self.tool_log = move.tool_log^
        self.final_model = move.final_model^
        self.final_stop = move.final_stop^
        self.in_tokens = move.in_tokens
        self.out_tokens = move.out_tokens
        self.first_ms = move.first_ms

    @staticmethod
    def from_spec(spec: String) raises -> Self:
        """`<cloud spec>|<local spec>[|<wait_s>[|<effort>[|<thinking>[|<tools spec>]]]]`: the hosted model as
        `ChatClient.from_spec` reads it (`anthropic:claude-haiku-5-5`; `off` = none), the local one as
        `LOCAL.from_spec` does (`native+w8a8`), the tools as `TOOLS.from_spec` does. `thinking`: `disabled`
        (Claude Haiku 5.5), `between_tools` (Claude Sonnet 5.5), "" (Claude Opus 5.5 always thinks)."""
        var parts = spec.split("|")
        if len(parts) < 2:
            raise Error("hybrid chat spec '" + spec + "': <cloud spec>|<local spec>[|wait_s[|effort[|thinking[|tools]]]]")
        var local = Self.LOCAL.from_spec(String(parts[1]))
        var wait_s = HYBRID_WAIT_S
        if len(parts) > 2 and String(parts[2]) != "":
            wait_s = Float64(String(parts[2]))
        var effort = String(parts[3]) if len(parts) > 3 and String(parts[3]) != "" else String("low")
        var thinking = String(parts[4]) if len(parts) > 4 else String("")
        var tools = Self.TOOLS.from_spec(String(parts[5]) if len(parts) > 5 else String(""))
        var cloud = Optional[ChatClient](None)
        var err = String("")
        if String(parts[0]) == "off":
            return Self(local^, tools^, cloud^, String("off"), wait_s)
        try:
            var c = ChatClient.from_spec(String(parts[0]))
            c.max_tokens = CLOUD_MAX_TOKENS
            c.effort = effort
            c.retries = 0       # a retry would only come after the local model has answered
            if thinking != "":
                c.extra(String("thinking"), String('{"type": "') + thinking + String('"}'))
            cloud = Optional(c^)
        except e:
            err = String(e)
        return Self(local^, tools^, cloud^, err^, wait_s)

    def set_reply_limits(mut self, max_tokens: Int) raises:
        # the hosted model keeps CLOUD_MAX_TOKENS, and gets none of a local server's template arguments
        self.local.set_reply_limits(max_tokens)

    def loading(self) -> Bool:
        return self.local.loading()

    def load_failed(self) -> Bool:
        return self.local.load_failed()

    def warm_up(mut self):
        self.local.warm_up()
        if self.cloud:
            self.cloud.value().warm_up()
            self.tools.warm_up()

    def prepare(mut self, system: String) raises:
        # the local model computes the prompt while the person speaks: ready if it has to answer
        self.local.prepare(system)

    def start(
        mut self,
        ref messages: List[ChatMessage],
        system: String = String(""),
        tools: List[ToolSpec] = List[ToolSpec](),
        stream: Bool = True,
    ) raises:
        self.plain = messages.copy()
        self.msgs = with_traces(messages, self.traces)
        self.n_asked = len(self.msgs)
        self.system = system
        self.tools_in = tools.copy()
        self.stream = stream
        self.got_first = False
        self.round_text = False
        self.broken = String("")
        self.finished = False
        self.acc = String("")
        self.why_local = String("")
        self.rounds = 0
        self.calls = List[ToolCall]()
        self.in_tools = False
        self.tool_log = String("")
        self.in_tokens = 0
        self.out_tokens = 0
        self.first_ms = 0.0
        self.t0 = perf_counter_ns()
        if not self.cloud:
            self._to_local(String("no hosted model: ") + self.cloud_error)
            return
        try:
            self._send()
            self.using = _H_CLOUD
            self.by = String("cloud ") + self.cloud.value().model
        except e:
            self._to_local(String("not sent: ") + String(e))

    def _send(mut self) raises:
        """The hosted request, with the tools (every round: a request whose history holds a tool call must
        declare them); always streamed: the first text is what tells a live call from a dead one."""
        var specs = self.tools_in.copy()
        var ts = self.tools.specs()
        for i in range(len(ts)):
            specs.append(ts[i].copy())
        var sys = self.system.copy()
        var note = self.tools.cloud_note()
        if note != "":
            sys = (sys + "\n\n" + note) if sys != "" else note
        self.cloud.value().start(self.msgs, sys, specs, True)
        self.pre_len = self.acc.byte_length()
        self.rounds += 1
        self.round_text = False
        self.t_round = perf_counter_ns()

    def _last_user(self) -> String:
        for i in range(len(self.plain) - 1, -1, -1):
            if self.plain[i].role == "user":
                return self.plain[i].text.copy()
        return String("")

    def _keep_trace(mut self):
        """The reply in flight used tools and their results have been answered: keep its tool turns."""
        if self.in_tools or len(self.msgs) <= self.n_asked or self.acc == "":
            return
        var turns = List[ChatMessage]()
        for i in range(self.n_asked, len(self.msgs)):
            turns.append(self.msgs[i].copy())
        var pre = String(self.acc[byte=0:self.pre_len])
        self.traces.append(ToolTrace(self.acc.copy(), pre^, turns^))
        if len(self.traces) > MAX_TRACES:
            _ = self.traces.pop(0)

    def _to_local(mut self, why: String) raises:
        """The same request to the local model, with the facts it asked for that need no network."""
        if self.using == _H_CLOUD and self.cloud:
            try:
                self.cloud.value().cancel()
            except:
                pass
        if self.in_tools:
            self.tools.cancel()
            self.in_tools = False
        self.why_local = why
        self.by = String("local: the hosted model ") + why
        self.using = _H_LOCAL
        var asked = self.plain.copy()
        var facts = self.tools.offline_facts(self._last_user())
        var sys = self.system.copy()
        if facts != "":
            sys = (sys + "\n\n" + facts) if sys != "" else facts
            self.by += String(" (+ facts: ") + facts.replace("\n", " ") + String(")")
        self.local.start(asked, sys, self.tools_in, self.stream)

    def _waited_s(self) -> Float64:
        return Float64(perf_counter_ns() - self.t_round) / 1e9

    def _tools_step(mut self) raises:
        """Advance the tool calls; when all have answered, send the request again with their results."""
        if not self.tools.poll():
            return
        var c = self.calls[self.k_call].copy()
        var ms = (perf_counter_ns() - self.t_call) // 1_000_000
        self.tool_log += (String(", ") if self.tool_log != "" else String("")) + c.name + String(" ") + String(ms) + String(" ms")
        if self.tools.failed():
            self.tool_log += String(" (failed)")
        self.msgs.append(ChatMessage.tool_result(c.id.copy(), self.tools.answer(), self.tools.failed()))
        self.k_call += 1
        if self.k_call < len(self.calls):
            self.t_call = perf_counter_ns()
            self.tools.begin(self.calls[self.k_call])
            return
        self.in_tools = False
        self._send()

    def _round_over(mut self) raises:
        """The hosted answer in flight is complete: run its tools, or end the reply."""
        var r = self.cloud.value().result()
        self.in_tokens += r.input_tokens
        self.out_tokens += r.output_tokens
        if self.first_ms == 0.0 and r.first_token_ms > 0.0:
            self.first_ms = Float64(self.t_round - self.t0) / 1e6 + r.first_token_ms
        self.final_model = r.model.copy()
        self.final_stop = r.stop_reason.copy()
        if len(r.tool_calls) > 0 and self.rounds <= MAX_TOOL_ROUNDS:   # `rounds` = requests sent so far
            self.msgs.append(r.message.copy())
            self.calls = r.tool_calls.copy()
            self.k_call = 0
            self.in_tools = True
            self.t_call = perf_counter_ns()
            try:
                self.tools.begin(self.calls[0])
            except e:
                self.in_tools = False
                self.msgs.append(ChatMessage.tool_result(self.calls[0].id.copy(), String(e), True))
                self._send()
            return
        if not self.got_first:
            self._to_local(String("no text in its answer"))
            return
        self.finished = True
        self._keep_trace()

    def poll(mut self, timeout_ms: Int = 0) raises -> String:
        if self.using == _H_LOCAL:
            return self.local.poll(timeout_ms)
        if self.using != _H_CLOUD or self.broken != "" or self.finished:
            return String("")
        try:
            if self.in_tools:
                self._tools_step()
                return String("")
            var d = self.cloud.value().poll(timeout_ms)
            if d.byte_length() > 0:
                if not self.round_text and self.acc != "" and not self.acc.endswith(" ") and not d.startswith(" "):
                    d = " " + d.copy()
                self.round_text = True
                self.got_first = True
                self.acc += d
                return d^
            if self.cloud.value().done():
                self._round_over()
                if self.using == _H_LOCAL:
                    return self.local.poll(timeout_ms)
                return String("")
            if not self.got_first and not self.cloud.value().calling_tool() and self._waited_s() > self.wait_s:
                self._to_local(String("no text after ") + String(round(self.wait_s, 2)) + String(" s"))
                return self.local.poll(timeout_ms)
        except e:
            if not self.got_first:
                self._to_local(String("failed: ") + String(e))
                return self.local.poll(timeout_ms)
            self.broken = String(e)
        return String("")

    def done(self) -> Bool:
        if self.using == _H_LOCAL:
            return self.local.done()
        if self.using == _H_CLOUD:
            return self.finished or self.broken != ""
        return True

    def result(mut self) raises -> ChatResponse:
        if self.using == _H_LOCAL:
            var r = self.local.result()
            r.model = r.model + String(" (local: the hosted model ") + self.why_local + String(")")
            self.using = _H_NONE
            return r^
        if self.using != _H_CLOUD:
            raise Error("hybrid chat: result() with nothing started")
        self.using = _H_NONE
        var r = ChatResponse()
        r.text = self.acc
        r.input_tokens = self.in_tokens
        r.output_tokens = self.out_tokens
        r.first_token_ms = self.first_ms
        r.latency_ms = Float64(perf_counter_ns() - self.t0) / 1e6
        r.message = ChatMessage.assistant(self.acc.copy())
        if self.broken != "":
            r.stop_reason = String("error")
            r.model = self.cloud.value().model + String(" (cut: ") + self.broken + String(")")
        else:
            r.stop_reason = self.final_stop.copy()
            r.model = String("cloud ") + self.final_model
        return r^

    def answered_by(self) -> String:
        if self.tool_log != "":
            return self.by + String("; tools: ") + self.tool_log
        return self.by

    def cancel(mut self) raises:
        if self.using == _H_LOCAL:
            self.local.cancel()
        elif self.using == _H_CLOUD and self.cloud:
            if self.in_tools:
                self.tools.cancel()
                self.in_tools = False
            elif not self.finished:
                self._keep_trace()      # capped or cut after its tools' results: they explain its words
            self.cloud.value().cancel()
        self.using = _H_NONE
