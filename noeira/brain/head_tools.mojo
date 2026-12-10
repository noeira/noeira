# +--------------------------------------------------------------------------+ #
# | The head's tools — the time, the place it is in, the weather there
# +--------------------------------------------------------------------------+ #
"""`HeadTools`: what the head's hosted reply model may call during a reply
(`noeira.ai.hybrid_chat.ChatTools`), and `place.json`, the place the robot
remembers it is in (docs/ROBOT_BRAIN_PLAN.md §25).

    comptime LLM = HybridChat[Lfm3ChatService, HeadTools]
    var llm = LLM.from_spec(cloud + "|native+w8a8|1.5|low|disabled|" + robot_dir("noe_head"))

| Tool | Answers | Network |
|---|---|---|
| `get_time_and_place` | the local date and time, and the place it remembers | none |
| `get_weather(day)`   | now and the day's forecast at that place (Open-Meteo: no key, no account) | ~0.2 s |
| `remember_place(place, town)` | keeps the place a person told it, across restarts; finds the town's coordinates for the weather | ~0.2 s |

THE PLACE IS TOLD, NOT GUESSED. Nothing locates the robot: a person says
« tu es à Lyon, dans mon bureau » and the model calls `remember_place`. It goes
to `<robot dir>/place.json` (written whole and atomically, as `places.json`),
read again at the next start. A place told again replaces it.

⚠ WHAT LEAVES THE ROBOT. `remember_place` sends the TOWN's name to Open-Meteo's
geocoder, and `get_weather` sends its coordinates (as the geocoder gave them:
the town's centre, not the house). The words the person used for the place
(« dans le bureau de Denis ») stay in the file, and go to the reply model only.

THE LOCAL MODEL (no tools) gets the same facts when it answers instead
(`offline_facts`): the time and the place when the sentence asks for them, and
for the weather that it cannot get it now (the hosted model failed: the network
is the likely cause).

THE TIME IS THE ROBOT'S CLOCK in the robot's timezone (`localtime_r`'s offset),
written in English words: the model says it in the person's language.
"""

from std.ffi import external_call
from std.os import makedirs
from std.os.path import exists
from std.time import perf_counter_ns

from noeira.ai.chat import ToolCall, ToolSpec
from noeira.ai.hybrid_chat import ChatTools
from noeira.ai.transport import warm_up as warm_connection
from noeira.core.run import civil_from_days, epoch_seconds
from noeira.io.fileio import read_file_bytes, write_text_atomic
from noeira.io.http import HttpClient
from noeira.io.json import JsonDoc, JsonWriter, parse_json

comptime TOOL_NET_TIMEOUT_S: Float64 = 4.0
"""A weather or geocoder call that has not answered by then fails (the model says it could not)."""

comptime _T_NONE: Int = 0
comptime _T_WEATHER: Int = 1
comptime _T_GEOCODE: Int = 2


# ═══════════════════════════════════════════════════════════════════════════
# The place
# ═══════════════════════════════════════════════════════════════════════════


struct RobotPlace(Copyable, Movable):
    var said: String
    """The place as the person put it, in their words (« dans le bureau de Denis, à Lyon »)."""
    var town: String
    var lat: Float64
    var lon: Float64
    var located: Bool
    """`lat`/`lon` are the town's (the geocoder found it)."""
    var timezone: String

    def __init__(out self):
        self.said = String("")
        self.town = String("")
        self.lat = 0.0
        self.lon = 0.0
        self.located = False
        self.timezone = String("")

    def known(self) -> Bool:
        return self.said != "" or self.town != ""

    def text(self) -> String:
        """How the place reads in a tool's answer."""
        if self.said != "" and self.town != "" and self.said.lower().find(self.town.lower()) < 0:
            return self.said + " (town: " + self.town + ")"
        return self.said if self.said != "" else self.town


def load_place(dir: String) -> RobotPlace:
    """`<dir>/place.json`, or an unknown place (no file, or a file that cannot be read)."""
    var p = RobotPlace()
    var path = dir + "/place.json"
    if dir == "" or not exists(path):
        return p^
    try:
        var d = parse_json(read_file_bytes(path))
        var r = d.root()
        p.said = d.string(d.field(r, "said"))
        p.town = d.string(d.field(r, "town"))
        if d.field(r, "lat") >= 0 and d.field(r, "lon") >= 0:
            p.lat = d.number(d.field(r, "lat"))
            p.lon = d.number(d.field(r, "lon"))
            p.located = True
        if d.field(r, "timezone") >= 0:
            p.timezone = d.string(d.field(r, "timezone"))
    except:
        return RobotPlace()
    return p^


def save_place(dir: String, ref p: RobotPlace) raises:
    var w = JsonWriter()
    w.begin_object()
    w.member("said", p.said)
    w.member("town", p.town)
    if p.located:
        w.key("lat")
        w.number(p.lat)
        w.key("lon")
        w.number(p.lon)
        w.member("timezone", p.timezone)
    w.end_object()
    makedirs(dir, exist_ok=True)
    write_text_atomic(dir + "/place.json", w.done() + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# The time
# ═══════════════════════════════════════════════════════════════════════════


def local_offset_s(epoch: Int) -> Int:
    """The robot's UTC offset at `epoch`, in seconds (`localtime_r`'s `tm_gmtoff`: byte 40 of a `struct tm`
    on Linux and macOS, after nine ints and their padding)."""
    var t = Int64(epoch)
    var tm = Array[Int64, 8](fill=0)
    _ = external_call["localtime_r", Int](Pointer(to=t), tm.unsafe_ptr())
    return Int(tm[5])


def _two(n: Int) -> String:
    return (String("0") + String(n)) if n < 10 else String(n)


def local_time_text(epoch: Int) -> String:
    """`Friday 4 December 2026, 17:05`: the robot's local time, in English words."""
    var t = epoch + local_offset_s(epoch)
    var days = t // 86400
    var rem = t - days * 86400
    var ymd = civil_from_days(days)
    var wd: List[String] = ["Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday"]
    var mo: List[String] = ["January", "February", "March", "April", "May", "June", "July", "August",
                            "September", "October", "November", "December"]
    return (wd[((days % 7) + 7) % 7] + " " + String(ymd[2]) + " " + mo[ymd[1] - 1] + " " + String(ymd[0])
            + ", " + _two(rem // 3600) + ":" + _two((rem // 60) % 60))


# ═══════════════════════════════════════════════════════════════════════════
# The weather
# ═══════════════════════════════════════════════════════════════════════════


def weather_words(code: Int) -> String:
    """A WMO weather code (Open-Meteo's `weather_code`) in words."""
    if code == 0:
        return String("clear sky")
    if code == 1:
        return String("mainly clear")
    if code == 2:
        return String("partly cloudy")
    if code == 3:
        return String("overcast")
    if code == 45 or code == 48:
        return String("fog")
    if code >= 51 and code <= 57:
        return String("drizzle")
    if code >= 61 and code <= 67:
        return String("rain")
    if code >= 71 and code <= 77:
        return String("snow")
    if code >= 80 and code <= 82:
        return String("rain showers")
    if code == 85 or code == 86:
        return String("snow showers")
    if code >= 95:
        return String("thunderstorm")
    return String("weather code ") + String(code)


def _deg(v: Float64) -> String:
    return String(Int(round(v))) + " °C"


def weather_text(ref d: JsonDoc, day: Int, where: String) raises -> String:
    """Open-Meteo's forecast answer as the model reads it: now (today only) and the day's range."""
    var r = d.root()
    var daily = d.field(r, "daily")
    var t = String("Weather at ") + where + ", " + (String("today") if day == 0 else String("tomorrow") if day == 1
                                                     else String("the day after tomorrow")) + ": "
    if day == 0:
        var cur = d.field(r, "current")
        t += ("now " + _deg(d.number(d.field(cur, "temperature_2m"))) + " (feels like "
              + _deg(d.number(d.field(cur, "apparent_temperature"))) + "), "
              + weather_words(Int(d.number(d.field(cur, "weather_code")))) + ", wind "
              + String(Int(round(d.number(d.field(cur, "wind_speed_10m"))))) + " km/h. The day: ")
    t += (weather_words(Int(d.number(d.at(d.field(daily, "weather_code"), day)))) + ", from "
          + _deg(d.number(d.at(d.field(daily, "temperature_2m_min"), day))) + " to "
          + _deg(d.number(d.at(d.field(daily, "temperature_2m_max"), day))) + ", chance of rain "
          + String(Int(d.number(d.at(d.field(daily, "precipitation_probability_max"), day)))) + " %.")
    return t


def _url_word(s: String) -> String:
    """`s` percent-encoded for a query string (every byte but letters, digits and `-._~`)."""
    var out = String("")
    var hex = "0123456789ABCDEF"
    for b in s.as_bytes():
        var c = Int(b)
        if (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 45 or c == 46 or c == 95 or c == 126:
            out += chr(c)
        else:
            out += "%" + String(hex[byte=c // 16]) + String(hex[byte=c % 16])
    return out


# ═══════════════════════════════════════════════════════════════════════════
# The tools
# ═══════════════════════════════════════════════════════════════════════════


def _has_any(t: String, ref words: List[String]) -> Bool:
    for w in words:
        if t.find(w) >= 0:
            return True
    return False


struct HeadTools(ChatTools):
    var dir: String
    var place: RobotPlace
    var http: Optional[HttpClient]
    var kind: Int
    """The network call in flight: none, the weather, the geocoder."""
    var day: Int
    var t0: Int
    var ready: Bool
    var out: String
    var bad: Bool
    var save_error: String
    var weather_url: String
    var geo_url: String
    """The services' endpoints (a test points them at a stand-in)."""

    def __init__(out self, var dir: String):
        self.weather_url = String("https://api.open-meteo.com/v1/forecast")
        self.geo_url = String("https://geocoding-api.open-meteo.com/v1/search")
        self.dir = dir^
        self.place = load_place(self.dir)
        self.http = Optional[HttpClient](None)
        self.kind = _T_NONE
        self.day = 0
        self.t0 = 0
        self.ready = True
        self.out = String("")
        self.bad = False
        self.save_error = String("")

    def __init__(out self, *, deinit move: Self):
        self.dir = move.dir^
        self.place = move.place^
        self.http = move.http^
        self.kind = move.kind
        self.day = move.day
        self.t0 = move.t0
        self.ready = move.ready
        self.out = move.out^
        self.bad = move.bad
        self.save_error = move.save_error^
        self.weather_url = move.weather_url^
        self.geo_url = move.geo_url^

    @staticmethod
    def from_spec(spec: String) raises -> Self:
        """`spec` = the robot's directory (`place.json` is read from it and written to it)."""
        return Self(spec.copy())

    def specs(self) -> List[ToolSpec]:
        var s = List[ToolSpec]()
        s.append(ToolSpec(
            String("get_time_and_place"),
            String("The current local date and time, and the place you are in (as you were told it). "
                   + "Call it when you are asked the time, the date, the day, or where you are."),
            String('{"type": "object", "properties": {}}')))
        s.append(ToolSpec(
            String("get_weather"),
            String("The weather where you are, from a weather service: now and the day's forecast. "
                   + "Call it when you are asked about the weather, the temperature, rain, or what to wear outside."),
            String('{"type": "object", "properties": {"day": {"type": "string", "enum": ["today", "tomorrow", '
                   + '"day after tomorrow"], "description": "Which day; today unless another is asked."}}, '
                   + '"required": ["day"]}')))
        s.append(ToolSpec(
            String("remember_place"),
            String("Remember the place you are in, when a person tells you where you are (for example "
                   + "« tu es à Lyon, dans mon bureau »). It is kept after you are restarted, and it is where "
                   + "the weather is looked up. Only for where YOU are, not where someone else is or goes."),
            String('{"type": "object", "properties": {"place": {"type": "string", "description": '
                   + '"The place in the person\'s own words."}, "town": {"type": "string", "description": '
                   + '"The town or city, alone, as a name a map would know."}}, "required": ["place", "town"]}')))
        return s^

    def _client(mut self) raises:
        if not self.http:
            var h = HttpClient()
            h.timeout_ms(Int(TOOL_NET_TIMEOUT_S * 1000), 3000)
            self.http = Optional(h^)

    def _done(mut self, var text: String, failed: Bool = False):
        self.out = text^
        self.bad = failed
        self.ready = True
        self.kind = _T_NONE

    def begin(mut self, ref call: ToolCall) raises:
        self.ready = False
        self.bad = False
        self.out = String("")
        self.t0 = perf_counter_ns()
        if call.name == "get_time_and_place":
            var t = String("It is ") + local_time_text(epoch_seconds()) + ". "
            if self.place.known():
                t += "You are " + self.place.text() + "."
            else:
                t += "Nobody has told you where you are: you do not know the place."
            self._done(t^)
            return
        if call.name == "get_weather":
            var d = call.args()
            var day_s = String("today")
            if d.field(d.root(), "day") >= 0:
                day_s = d.string(d.field(d.root(), "day"))
            self.day = 1 if day_s == "tomorrow" else 2 if day_s.startswith("day after") else 0
            if not self.place.located:
                self._done(String("You do not know which town you are in, so the weather cannot be looked up: "
                                  + "ask the person where you are."), True)
                return
            self._client()
            self.kind = _T_WEATHER
            self.http.value().start(String("GET"), self.weather_url + "?latitude="
                + String(round(self.place.lat, 3)) + "&longitude=" + String(round(self.place.lon, 3))
                + "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m"
                + "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
                + "&timezone=auto&forecast_days=3")
            return
        if call.name == "remember_place":
            var d = call.args()
            var p = RobotPlace()
            if d.field(d.root(), "place") >= 0:
                p.said = d.string(d.field(d.root(), "place"))
            if d.field(d.root(), "town") >= 0:
                p.town = d.string(d.field(d.root(), "town"))
            self.place = p^
            self._save()
            if self.place.town == "":
                self._done(String("Remembered: you are ") + self.place.text()
                           + ". No town was given, so the weather cannot be looked up yet.")
                return
            self._client()
            self.kind = _T_GEOCODE
            self.http.value().start(String("GET"), self.geo_url + "?name="
                + _url_word(self.place.town) + "&count=1&format=json")
            return
        self._done(String("There is no tool called ") + call.name + ".", True)

    def _save(mut self):
        try:
            save_place(self.dir, self.place)
            self.save_error = String("")
        except e:
            self.save_error = String(e)

    def poll(mut self) -> Bool:
        if self.ready:
            return True
        var el = Float64(perf_counter_ns() - self.t0) / 1e9
        try:
            if not self.http.value().poll(0):
                if el > TOOL_NET_TIMEOUT_S + 0.5:
                    self.http.value().cancel()
                    self._fail_net(String("no answer"))
                return self.ready
            var r = self.http.value().finish()
            if not r.ok():
                self._fail_net(String("status ") + String(r.status))
                return True
            var d = parse_json(r^.take_body())
            if self.kind == _T_WEATHER:
                self._done(weather_text(d, self.day, self.place.town))
            else:
                var res = d.field(d.root(), "results")
                if d.size(res) == 0:
                    self._done(String("Remembered: you are ") + self.place.text() + ". But no town called '"
                               + self.place.town + "' was found, so the weather cannot be looked up there.")
                    return True
                var g = d.at(res, 0)
                self.place.lat = d.number(d.field(g, "latitude"))
                self.place.lon = d.number(d.field(g, "longitude"))
                self.place.located = True
                if d.field(g, "timezone") >= 0:
                    self.place.timezone = d.string(d.field(g, "timezone"))
                var found = d.string(d.field(g, "name"))
                if d.field(g, "country") >= 0:
                    found += ", " + d.string(d.field(g, "country"))
                self._save()
                self._done(String("Remembered: you are ") + self.place.text() + " (found on the map: " + found + ").")
        except e:
            self._fail_net(String(e))
        return self.ready

    def _fail_net(mut self, why: String):
        if self.kind == _T_GEOCODE:
            self._done(String("Remembered: you are ") + self.place.text()
                       + ". But the map service did not answer (" + why + "), so the weather cannot be looked up yet.")
        else:
            self._done(String("The weather service did not answer (") + why + ").", True)

    def answer(self) -> String:
        if self.save_error != "":
            return self.out + " (But it could not be written down: " + self.save_error + ".)"
        return self.out.copy()

    def failed(self) -> Bool:
        return self.bad

    def cancel(mut self):
        if not self.ready and self.http:
            try:
                self.http.value().cancel()
            except:
                pass
        self.ready = True
        self.kind = _T_NONE

    def warm_up(mut self):
        """The weather service's connection, opened before the loop when the place is known: the first
        weather call of the live session took 1.5 s against 0.13 s for the next (TLS on a cold
        connection; 2026-12-04). ⚠ Only as long as the server keeps an idle connection."""
        if not self.place.located:
            return
        try:
            self._client()
            warm_connection(self.http.value(), self.weather_url, 3000)
        except:
            pass

    def cloud_note(self) -> String:
        """⚠ « FIRST, BEFORE SAYING ANYTHING »: the reply is capped at a few sentences, and the text said before a
        tool call counts. In the replay Haiku said « Je ne peux pas le savoir pour l'instant. Je vais la
        demander. », called the weather, and the cap had cut the reply before the result came."""
        return String("You have tools for the date and time, the place you are in, and the weather there. "
                      + "When an answer depends on one of them, call it FIRST, before saying anything, and call it "
                      + "again each time you need it: the results of earlier calls are not shown in this "
                      + "conversation, but what you said from them was true.")

    def offline_facts(mut self, sentence: String) -> String:
        """The time, the place, or « no weather now », each only when `sentence` asks for it (a small model
        talks about whatever its prompt names: `views._still_stable`'s note)."""
        var t = sentence.lower()
        var lines = List[String]()
        var time_w: List[String] = ["heure", "quel jour", "quelle date", "on est le", "date", "what time", "what day",
                                    "the date", "today's", "aujourd'hui on est"]
        var place_w: List[String] = ["où es-tu", "où est-ce", "où on est", "où sommes", "où tu es", "tu es où", "on est où", "quelle ville",
                                     "dans quelle", "c'est où", "c'est quoi ici", "where are", "which town", "which city"]
        var weather_w: List[String] = ["météo", "meteo", "quel temps", "pleut", "pleuvoir", "pluie", "neige",
                                       "température", "temperature", "fait froid", "fait chaud", "soleil",
                                       "weather", "rain"]
        if _has_any(t, time_w):
            lines.append(String("It is ") + local_time_text(epoch_seconds()) + ".")
        if _has_any(t, place_w):
            if self.place.known():
                lines.append(String("You are ") + self.place.text() + ".")
            else:
                lines.append(String("Nobody has told you where you are."))
        if _has_any(t, weather_w):
            lines.append(String("You cannot get the weather right now: you have no internet connection."))
        if len(lines) == 0:
            return String("")
        var out = String("Facts you were asked about:")
        for l in lines:
            out += "\n- " + l
        return out^
