# +--------------------------------------------------------------------------+ #
# | A model's reply as text a voice can say
# +--------------------------------------------------------------------------+ #
"""`spoken_text(reply)`: what goes to a speech synthesiser and to the log.

A reply model writes for a screen: an emoji after a joke, `*emphasis*`, a
stray pictograph. A synthesiser reads those aloud or stumbles on them (Kokoro's
G2P has no word for U+1F604), so they are removed HERE, by rule, whatever the
prompt asked: 8 to 10 of 172 replies carried an emoji with LFM3-1.7B on the
room demo's prompts (docs/ROBOT_BRAIN_PLAN.md, B1).

Removed: emoji and pictographs (U+1F000 and above, U+2190-21FF, U+2600-27BF,
U+2B00-2BFF), the variation selector U+FE0F and the joiner U+200D that glue
them, `*` and backticks. Runs of spaces left behind collapse to one, a space
left before `.,!?;:` at the end goes, and the ends are trimmed. Letters,
accents, digits and punctuation are untouched.

`spoken_sentence_end` / `spoken_clause_end`: where a reply being written can
be cut into pieces to say. `spoken_cap_end`: where a reply capped at so many
sentences ends (the voice loop's `set_reply_sentences`); `spoken_words`
counts the words it goes by. `spoken_unfinished`: whether a transcript taken
at a pause reads as a sentence still going on.
"""

comptime SPOKEN_CAP_MIN_WORDS: Int = 3
"""A sentence under this many words does not count toward a cap: « Oui ! »,
« D'accord. », « Bien sûr ! » lead the sentence that answers, they are not it."""


def spoken_text(reply: String) -> String:
    var b = List[UInt8]()
    for x in reply.as_bytes():
        b.append(x)
    var out = List[UInt8]()
    var n = len(b)
    var i = 0
    while i < n:
        var c = Int(b[i])
        if c >= 0xF0 and i + 3 < n:
            # four bytes: U+10000 and above. U+1F000.. (F0 9F ..) are the pictographs.
            if c == 0xF0 and Int(b[i + 1]) >= 0x9F:
                i += 4
                continue
            for k in range(4):
                out.append(b[i + k])
            i += 4
            continue
        if c >= 0xE0 and i + 2 < n:
            var d = Int(b[i + 1])
            var e = Int(b[i + 2])
            var drop = False
            if c == 0xE2:
                # U+2190-21FF arrows, U+2600-27BF symbols and dingbats, U+2B00-2BFF, U+200D
                drop = (d == 0x86 or d == 0x87 or (d >= 0x98 and d <= 0x9E) or d == 0xAC or d == 0xAD
                        or (d == 0x80 and e == 0x8D))
            elif c == 0xEF:
                drop = d == 0xB8 and e == 0x8F  # U+FE0F
            if not drop:
                out.append(b[i])
                out.append(b[i + 1])
                out.append(b[i + 2])
            i += 3
            continue
        if c == 42 or c == 96:  # * and `
            i += 1
            continue
        if c == 32 and len(out) > 0 and Int(out[len(out) - 1]) == 32:
            i += 1
            continue
        out.append(b[i])
        i += 1
    # the ends
    while len(out) > 0 and (Int(out[len(out) - 1]) == 32 or Int(out[len(out) - 1]) == 10):
        _ = out.pop()
    var start = 0
    while start < len(out) and (Int(out[start]) == 32 or Int(out[start]) == 10):
        start += 1
    var t = List[UInt8]()
    for k in range(start, len(out)):
        t.append(out[k])
    return String(unsafe_from_utf8=Span(t))


def spoken_sentence_end(text: String, start: Int) -> Int:
    """Where the first finished sentence of `text[start:]` ends (a byte index
    past its last mark), or -1 while none has finished. For a reply spoken
    sentence by sentence while it is still being written.

    A sentence is finished by `.`, `!`, `?` or `…` (with the marks, quotes and
    brackets right after them: `?!`, `...`, `.»`, `!)`) FOLLOWED BY A BLANK, or
    by a line break. ⚠ THE BLANK IS WHAT WAITS FOR THE NEXT TOKEN: `2.5`,
    `3,5 m.` at the very end and `Noé.` with nothing after it are not
    finished yet, as the next token can still be `5` or `com`. The end of the
    reply says the rest (`spoken_text` of what is left). French puts a blank
    BEFORE `!` and `?` (« Oui ! »): the blank after the mark still closes it.
    A piece of blanks only is not a sentence. `M. Dupont` cuts after `M.`
    (rare in a robot's reply; it is said in two pieces, not lost)."""
    var b = text.as_bytes()
    var n = len(b)
    var i = start
    var seen_word = False
    while i < n:
        var c = Int(b[i])
        if c == 10:
            if seen_word:
                return i + 1
            i += 1
            continue
        var mark = c == 46 or c == 33 or c == 63          # . ! ?
        var mlen = 1
        if c == 0xE2 and i + 2 < n and Int(b[i + 1]) == 0x80 and Int(b[i + 2]) == 0xA6:
            mark = True                                   # … U+2026
            mlen = 3
        if mark and seen_word:
            var j = i + mlen
            # more marks, closing quotes and brackets: `?!`, `...`, `."`, `.»` (C2 BB), `!)`
            while j < n:
                var d = Int(b[j])
                if d == 46 or d == 33 or d == 63 or d == 34 or d == 39 or d == 41 or d == 93:
                    j += 1
                elif d == 0xC2 and j + 1 < n and Int(b[j + 1]) == 0xBB:
                    j += 2
                elif d == 0xE2 and j + 2 < n and Int(b[j + 1]) == 0x80 and Int(b[j + 2]) == 0xA6:
                    j += 3
                else:
                    break
            # « … blague. » : French puts a blank BEFORE the closing guillemet (a space, U+00A0 or U+202F);
            # cut before it, « Vous avez demandé : « Raconte-moi une blague. » was said without its »
            # and the quotation's sentence counted as the reply's (the head's replay, 2026-12-04)
            var k = j
            if k < n and Int(b[k]) == 32:
                k += 1
            elif k + 1 < n and Int(b[k]) == 0xC2 and Int(b[k + 1]) == 0xA0:
                k += 2
            elif k + 2 < n and Int(b[k]) == 0xE2 and Int(b[k + 1]) == 0x80 and Int(b[k + 2]) == 0xAF:
                k += 3
            if k > j and k + 1 < n and Int(b[k]) == 0xC2 and Int(b[k + 1]) == 0xBB:
                j = k + 2
                if j >= n:
                    return -1
            if j < n and (Int(b[j]) == 32 or Int(b[j]) == 10 or Int(b[j]) == 9):
                return j
            if j >= n:
                return -1   # the mark is the last thing written: wait for what comes after it
            i = j
            continue
        if c != 32 and c != 9 and not mark:
            seen_word = True
        i += mlen if mark else 1
    return -1


def _plain_word(w: String) -> String:
    """A word lowered, ASCII letters only lowered (accents kept), marks around it gone."""
    var out = String("")
    for cp in w.codepoints():
        var u = cp.to_u32()
        if u == 46 or u == 44 or u == 33 or u == 63 or u == 59 or u == 58 or u == 34 or u == 0xAB or u == 0xBB or u == 0x2026:
            continue
        if u == 0x2019:
            out += "'"          # ’ as '
        elif u >= 65 and u <= 90:
            out += chr(Int(u + 32))
        else:
            out += String(cp)
    return out^


def _unfinished_words() -> List[String]:
    """Words a sentence does not end on. ⚠ NOT « pas », « on », « so », « that », « car »: « Je ne sais pas. »,
    « Turn it on. », « I think so. », « a car » end there. A word missed here costs nothing; a word wrongly
    here costs the hold (`G1VoiceConfig.unfinished_hold_s`) on every sentence that ends with it."""
    return [
        # French: articles, prepositions, conjunctions, pronouns and verbs, and fillers
        "le", "la", "les", "l'", "un", "une", "des", "de", "du", "d'", "à", "au", "aux", "et", "ou", "mais", "donc",
        "que", "qu'", "qui", "parce", "pour", "avec", "sans", "dans", "sur", "sous", "par", "vers", "chez",
        "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "votre", "ce", "cet", "cette",
        "je", "j'", "c'était", "c'est", "était", "sont", "s'", "ne", "n'", "quand",
        "euh", "heu", "hum", "ben", "bah", "genre",
        # English
        "the", "a", "an", "and", "or", "but", "to", "of", "with", "for", "because", "about",
        "my", "your", "their", "our", "um", "uh", "er",
    ]


def spoken_unfinished(text: String) -> Bool:
    """Whether a transcript taken at a pause reads as a sentence the person has
    not finished: no closing mark (`.` `!` `?` `…`), or a last word a sentence
    does not end on (« la blague c'était », « je voudrais le », « euh. »).
    For the voice loop's `unfinished_hold_s`: such a pause is waited out
    longer before the turn is taken as over.

    ⚠ THE RECOGNISER PUNCTUATES WHAT IT HEARS, NOT WHAT IS MEANT: it wrote
    « Explique-moi la blague. » at the first pause of a sentence that went
    on. A closing mark is not proof of an end; a missing one, or a word like
    « c'était », is a fair sign of one still to come."""
    var t = String(text.strip())
    if t.byte_length() == 0:
        return False
    var words = t.split(" ")
    var last = String("")
    var k = len(words) - 1
    while k >= 0:
        var w = _plain_word(String(words[k]))
        if w.byte_length() > 0:
            last = w^
            break
        k -= 1
    if last == "":
        return False
    for f in _unfinished_words():
        if last == f:
            return True
    # an elided word at the end (« l' », « qu' ») is the start of the next
    if last.endswith("'"):
        return True
    var bb = t.as_bytes()
    var e = Int(bb[len(bb) - 1])
    if e == 46 or e == 33 or e == 63:
        return False
    if t.endswith("…") or t.endswith("»") or t.endswith("\""):
        return False
    return True


def spoken_words(text: String) -> Int:
    """The words of `text`: runs between blanks that hold a letter or a digit
    (any byte of a multi-byte character counts as a letter). « D'accord. » is
    one, « Bien sûr ! » two, « 4,5 m. » two."""
    var b = text.as_bytes()
    var n = 0
    var in_run = False
    var has = False
    for i in range(len(b) + 1):
        var c = Int(b[i]) if i < len(b) else 32
        if c == 32 or c == 9 or c == 10:
            if in_run and has:
                n += 1
            in_run = False
            has = False
        else:
            in_run = True
            if c >= 0x80 or (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122):
                has = True
    return n


def spoken_cap_end(text: String, sentences: Int, min_words: Int = SPOKEN_CAP_MIN_WORDS) -> Int:
    """Where `text` ends once it has said `sentences` sentences (a byte index,
    as `spoken_sentence_end` gives it), or -1 when it has not said that many
    FINISHED ones (yet: a reply still being written; or at all: its last
    sentence, with nothing after it, is never cut). A sentence of fewer than
    `min_words` words is said but not counted (`SPOKEN_CAP_MIN_WORDS`), so
    « Oui ! Je suis à la table. » is one sentence. `sentences` <= 0: no cap (-1).

    ⚠ THE ONE RULE FOR BOTH PATHS: the voice loop stops a streamed reply here
    and cuts a whole one here, so the two cannot say different things."""
    if sentences <= 0:
        return -1
    var at = 0
    var counted = 0
    while True:
        var e = spoken_sentence_end(text, at)
        if e < 0:
            return -1
        if spoken_words(String(text[byte = at : e])) >= min_words:
            counted += 1
            if counted >= sentences:
                return e
        at = e


def spoken_clause_end(text: String, start: Int, min_bytes: Int) -> Int:
    """Where the first clause of `text[start:]` ends (a byte index past its `,`
    `;` or `:`), or -1: a mark FOLLOWED BY A BLANK (so `4,5` and `10:30` are
    not cut) after at least `min_bytes` bytes of text (so « Oui, » is not a
    piece of its own: too short to cover the synthesis of the next piece).
    For the FIRST piece of a reply only (a one-sentence reply would otherwise
    wait for its whole sentence); a sentence's end is `spoken_sentence_end`."""
    var b = text.as_bytes()
    var n = len(b)
    var i = start
    while i < n and (Int(b[i]) == 32 or Int(b[i]) == 10 or Int(b[i]) == 9):
        i += 1
    var first = i
    while i < n:
        var c = Int(b[i])
        if (c == 44 or c == 59 or c == 58) and i - first + 1 >= min_bytes:
            if i + 1 < n and (Int(b[i + 1]) == 32 or Int(b[i + 1]) == 10 or Int(b[i + 1]) == 9):
                return i + 1
        i += 1
    return -1
