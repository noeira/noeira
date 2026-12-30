"""`<attach>` and `<frame>` — MJCF composition, expanded to flat text — S2.

## What this is for

The physics3d studio's scene file IS MJCF. MuJoCo already standardises
composition, so a scene is:

    <asset>
      <model name="cube" file="cube.xml"/>
    </asset>
    <worldbody>
      <frame pos="0.3 0 0.5"><attach model="cube" prefix="cube1_"/></frame>
    </worldbody>

⇒ **MuJoCo can load the scene file unchanged, so `mjModel` is the oracle for
the whole composer** — and `mj_saveLastXML` emits the flattened form, which
makes MuJoCo's own flattening the golden for this file. That is a far stronger
gate than "it parses", and it is the reason the format was chosen (see
`docs/PHYSICS3D_STUDIO_PLAN.md` §3).

`full_parser` knows neither element. Rather than teach it, this expands them
into flat text BEFORE it runs, so there is exactly one parser and the expander
produces text the existing one already reads. §10 risk 2: do not let the
studio become a second model path.

## The three steps

1. **splice** — `<attach>` is replaced by the sub-model's bodies;
2. **prefix** — every `name=` and every NAME REFERENCE in the sub-model gains
   the instance prefix, which is what lets two copies of `cube.xml` coexist;
3. **accumulate** — `<frame pos quat>` folds into its direct children's
   `pos`/`quat` and disappears, so no wrapper bodies appear and `nbody`
   matches the asset.

## ⚠⚠ The traps, each of which this tree has already paid for once

* **A dropped section is silent.** Handled by `merge_mjcf`'s completeness plus
  `resolve_includes`' post-check; see those.
* **A missed name reference is silent.** `full_parser` resolves some
  references to `-1` WITHOUT raising — an actuator with an unresolved `joint=`
  applies ZERO FORCE and `-1` is a legal sentinel, so nothing downstream can
  tell it from a tendon transmission. The whitelist below is therefore
  followed by `_check_resolved`, which fails on a reference naming nothing.
* **`<option>`/`<compiler>` are singletons, last-wins.** A prop carrying
  `<option timestep=…>` would silently retune the robot's physics, so they are
  taken from the BASE instance and an attached one raises.
* **Keyframes multiply, and each moves EVERY instance.** N instances of a
  keyframed asset give N keyframes each sized to the whole model, so loading
  `c1_home` also moves c2. Verified on MuJoCo 3.10.0. Keyframes come from the
  base only; an attached one raises.
* **A FREE JOINT CAN ONLY BE ATTACHED AT TOP LEVEL** — a hard MuJoCo error
  otherwise. A free-jointed prop must go in a world-level `<frame>`.

## ⚠ Asset paths are re-based, not copied

A sub-model's `<mesh file="assets/x.stl">` is relative to ITS directory, and
after splicing the host's directory is what `parse_xml_full` resolves against.
Every `file=` in a spliced `<asset>` is therefore rewritten to the sub-model's
directory first. Getting this wrong gives a mesh geom with no mesh — invisible
and uncollidable, exactly the failure the nameless-`<mesh>` bug produced.
"""

from std.math import pi

from .full_parser import _xyaxes_to_quat
from .flexcomp import (
    FlexcompSpec, read_flexcomps, expand_flexcomps, flexcomp_inside,
)

from .xml_parser import (
    _trim, _extract_attr, _extract_section_inner, _extract_section,
    _parse_euler_to_quat, _parse_zaxis_to_quat, _parse_axisangle_to_quat,
    _strip_xml_comments, _strip_wrapper, _normalize_freejoint,
    _parse_float, _find_tag, _file_stem, resolve_includes, merge_mjcf,
    _rebase_files, _class_attr, _class_parent, _last_compiler_attr,
)


def _ref_attrs() -> List[String]:
    """Attributes whose VALUE is a name that must gain the prefix.

    ⚠⚠ A WHITELIST, AND A MISS IS SILENT. An unprefixed reference either
    dangles (some paths raise, several do not — see the module header) or, far
    worse, resolves against ANOTHER INSTANCE's element of the same name, which
    is exactly what prefixing exists to prevent and produces a model that
    loads and is wrong.

    ⚠ `file` IS DELIBERATELY ABSENT. It is a PATH, not a name; prefixing it
    would break every mesh and texture. See `_rebase_files`.
    """
    var a = List[String]()
    for n in [
        "name", "class", "childclass",
        "joint", "joint1", "joint2", "jointinparent",
        "body", "body1", "body2",
        "site", "site1", "site2", "refsite", "sidesite",
        "cranksite", "slidersite",
        "geom", "geom1", "geom2",
        "mesh", "material", "texture", "hfield", "skin",
        "tendon", "tendon1", "tendon2",
        "actuator", "target", "objname", "sensor",
    ]:
        a.append(String(n))
    return a^


def _prefix_all(xml: String, prefix: String) -> String:
    """Prefix every name and name reference. Text-level, attribute by attribute.

    ⚠ THE VALUE IS REWRITTEN IN PLACE, so this walks occurrences of
    `attr="..."` rather than re-serialising tags — a re-serialiser would have
    to understand every element, and any attribute it did not know about would
    be dropped. Rewriting in place cannot lose anything it does not recognise.

    ⚠ AN EMPTY VALUE IS LEFT ALONE. `class=""` means "no class", and
    `class="cube1_"` would name a class that does not exist.
    """
    var out = xml
    for attr in _ref_attrs():
        var needle = attr + '="'
        var res = String("")
        var scan = 0
        while True:
            var at = out.find(needle, scan).or_else(-1)
            if at == -1:
                res += String(out[byte=scan : out.byte_length()])
                break
            # ⚠ THE CHARACTER BEFORE MUST BE A SEPARATOR, or `body=` also
            # matches the tail of `refbody=` and `joint=` the tail of
            # `sidejoint=`. Substring matching on attribute names is exactly
            # how a prefixer corrupts a model it was meant to namespace.
            var ok = at == 0
            if not ok:
                var prev = String(out[byte = at - 1 : at])
                ok = prev == " " or prev == "\t" or prev == "\n" or prev == "\r"
            var vs = at + needle.byte_length()
            var ve = out.find('"', vs).or_else(-1)
            if not ok or ve == -1:
                res += String(out[byte=scan : vs])
                scan = vs
                continue
            var val = String(out[byte=vs:ve])
            res += String(out[byte=scan:vs])
            if val.byte_length() > 0:
                res += prefix
            res += val + '"'
            scan = ve + 1
        out = res^
    return out^


# ═══════════════════════════════════════════════════════════════════════════
# quaternion helpers — local, to keep `parser` free of a `math3d` edge
# ═══════════════════════════════════════════════════════════════════════════


def _qmul(
    aw: Float64, ax: Float64, ay: Float64, az: Float64,
    bw: Float64, bx: Float64, by: Float64, bz: Float64,
) -> List[Float64]:
    var r = List[Float64]()
    r.append(aw * bw - ax * bx - ay * by - az * bz)
    r.append(aw * bx + ax * bw + ay * bz - az * by)
    r.append(aw * by - ax * bz + ay * bw + az * bx)
    r.append(aw * bz + ax * by - ay * bx + az * bw)
    return r^


def _qrot(
    qw: Float64, qx: Float64, qy: Float64, qz: Float64,
    vx: Float64, vy: Float64, vz: Float64,
) -> List[Float64]:
    var tx = 2.0 * (qy * vz - qz * vy)
    var ty = 2.0 * (qz * vx - qx * vz)
    var tz = 2.0 * (qx * vy - qy * vx)
    var r = List[Float64]()
    r.append(vx + qw * tx + qy * tz - qz * ty)
    r.append(vy + qw * ty + qz * tx - qx * tz)
    r.append(vz + qw * tz + qx * ty - qy * tx)
    return r^


def _vec3(s: String, d0: Float64, d1: Float64, d2: Float64) -> List[Float64]:
    var out = List[Float64]()
    out.append(d0)
    out.append(d1)
    out.append(d2)
    if s.byte_length() == 0:
        return out^
    var parts = List[String]()
    var cur = String("")
    for i in range(s.byte_length()):
        var ch = String(s[byte = i : i + 1])
        if ch == " " or ch == "\t" or ch == "\n":
            if cur.byte_length() > 0:
                parts.append(cur)
                cur = String("")
        else:
            cur += ch
    if cur.byte_length() > 0:
        parts.append(cur)
    for i in range(3):
        if i < len(parts):
            out[i] = _parse_float(parts[i])
    return out^


def _quat4(s: String) -> List[Float64]:
    var out = List[Float64]()
    out.append(1.0)
    out.append(0.0)
    out.append(0.0)
    out.append(0.0)
    if s.byte_length() == 0:
        return out^
    var parts = List[String]()
    var cur = String("")
    for i in range(s.byte_length()):
        var ch = String(s[byte = i : i + 1])
        if ch == " " or ch == "\t" or ch == "\n":
            if cur.byte_length() > 0:
                parts.append(cur)
                cur = String("")
        else:
            cur += ch
    if cur.byte_length() > 0:
        parts.append(cur)
    for i in range(4):
        if i < len(parts):
            out[i] = _parse_float(parts[i])
    return out^


def _f(v: Float64) -> String:
    """Enough digits that a round trip through text is exact for a pose.

    ⚠ SIX DECIMALS IS NOT ENOUGH and this is not a style choice: a quaternion
    written at MuJoCo's own print precision drifts the attached body by ~1e-7
    per level of nesting, which a record-for-record gate against `mjModel`
    sees immediately.
    """
    return String(v)


# ═══════════════════════════════════════════════════════════════════════════
# <frame> — accumulate into the direct children, then vanish
# ═══════════════════════════════════════════════════════════════════════════


def element_end(xml: String, open_at: String, start: Int) -> Int:
    """Byte just past the matching close of the element starting at `start`.

    Handles self-closing tags and nesting of the SAME tag name, which
    `<body>` inside `<body>` needs.

    ⚠ PUBLIC because `studio.structure` deletes and re-parents elements by
    span and must agree with the expander about where an element ENDS. Two
    nesting walkers is how a structural edit ends up cutting one `</body>`
    too few.
    """
    var tag_end = xml.find(">", start).or_else(-1)
    if tag_end == -1:
        return xml.byte_length()
    if tag_end >= 1 and String(xml[byte = tag_end - 1 : tag_end]) == "/":
        return tag_end + 1
    var depth = 1
    var pos = tag_end + 1
    var open_needle = "<" + open_at
    var close_needle = "</" + open_at
    while depth > 0 and pos < xml.byte_length():
        var no = _find_tag(xml, open_needle, pos)
        var nc = xml.find(close_needle, pos).or_else(-1)
        if nc == -1:
            return xml.byte_length()
        if no != -1 and no < nc:
            var oe = xml.find(">", no).or_else(-1)
            if oe == -1:
                return xml.byte_length()
            if not (oe >= 1 and String(xml[byte = oe - 1 : oe]) == "/"):
                depth += 1
            pos = oe + 1
        else:
            depth -= 1
            var ce = xml.find(">", nc).or_else(-1)
            pos = ce + 1 if ce != -1 else xml.byte_length()
    return pos


def _orient_wxyz(tag: String, deg: Float64, seq: String) -> List[Float64]:
    """An opening tag's orientation as [w, x, y, z] — `quat` if stated, else
    the one alternative MJCF allows (`axisangle`, `xyaxes`, `zaxis`,
    `euler`), else identity. Mirrors `ResolveOrientation`
    (user_objects.cc): `quat` wins outright. `deg` is the document's
    `<compiler angle>` factor and `seq` its `eulerseq`.

    ⚠ AUD-09 (docs/PHYSICS3D_MUJOCO_312_AUDIT.md). The frame fold read
    `quat` alone: a `<frame euler="0 0 -45">` (apptronik_apollo's fingers)
    folded as identity, and a child spelled with `euler` had its orientation
    shadowed by the `quat=` written over it."""
    var qs = _trim(_extract_attr(tag, "quat"))
    if qs.byte_length() > 0:
        return _quat4(qs)
    var aa = _trim(_extract_attr(tag, "axisangle"))
    var xy = _trim(_extract_attr(tag, "xyaxes"))
    var za = _trim(_extract_attr(tag, "zaxis"))
    var eu = _trim(_extract_attr(tag, "euler"))
    var t: Tuple[Float64, Float64, Float64, Float64]
    if aa.byte_length() > 0:
        t = _parse_axisangle_to_quat(aa, deg)
    elif xy.byte_length() > 0:
        t = _xyaxes_to_quat(xy)
    elif za.byte_length() > 0:
        t = _parse_zaxis_to_quat(za)
    elif eu.byte_length() > 0:
        t = _parse_euler_to_quat(eu, deg, seq)
    else:
        return _quat4(String(""))
    var out = List[Float64]()
    out.append(t[3])
    out.append(t[0])
    out.append(t[1])
    out.append(t[2])
    return out^


def _del_attr(tag: String, attr: String) -> String:
    """Remove `attr="..."` (or single-quoted) from an opening tag, with the
    whitespace before it. A no-op when absent."""
    for q in range(2):
        var needle = attr + (String('="') if q == 0 else String("='"))
        var quote = String('"') if q == 0 else String("'")
        var scan = 0
        while True:
            var f = tag.find(needle, scan).or_else(-1)
            if f == -1:
                break
            var ok = f == 0
            if not ok:
                var prev = String(tag[byte = f - 1 : f])
                ok = prev == " " or prev == "\t" or prev == "\n"
            if ok:
                var ve = tag.find(quote, f + needle.byte_length()).or_else(-1)
                if ve == -1:
                    return tag
                var s0 = f
                while s0 > 0:
                    var c = String(tag[byte = s0 - 1 : s0])
                    if c == " " or c == "\t" or c == "\n":
                        s0 -= 1
                    else:
                        break
                return (
                    String(tag[byte=0:s0])
                    + String(tag[byte = ve + 1 : tag.byte_length()])
                )
            scan = f + 1
    return tag


def _vec6(s: String) -> List[Float64]:
    """`fromto` as six floats (missing entries 0)."""
    var out = List[Float64]()
    for _ in range(6):
        out.append(0.0)
    var parts = List[String]()
    var cur = String("")
    for i in range(s.byte_length()):
        var ch = String(s[byte = i : i + 1])
        if ch == " " or ch == "\t" or ch == "\n":
            if cur.byte_length() > 0:
                parts.append(cur)
                cur = String("")
        else:
            cur += ch
    if cur.byte_length() > 0:
        parts.append(cur)
    for i in range(6):
        if i < len(parts):
            out[i] = _parse_float(parts[i])
    return out^


def _v3s(a: Float64, b: Float64, c: Float64) -> String:
    return _f(a) + " " + _f(b) + " " + _f(c)


def _apply_frame(
    inner: String,
    fpos: List[Float64],
    fq: List[Float64],
    fcc: String,
    deg: Float64,
    seq: String,
) -> String:
    """Fold a frame's transform into each DIRECT CHILD element of `inner`.

    MuJoCo: "a pure coordinate transformation that can wrap any group of
    elements in the kinematic tree… after compilation, frame elements
    disappear and their transformation is accumulated in their direct
    children" (XMLreference, `frame`).

    ⚠ DIRECT CHILDREN ONLY. A grandchild's pose is already relative to its
    parent, so touching it would apply the frame twice — the classic
    double-transform, which looks like a scaling error rather than a
    duplicated rotation.

    What the fold touches, per child (AUD-09):
      * every element: `pos` (rotated by the frame, then offset);
      * body / geom / site / camera / nested frame: the orientation, read
        through `_orient_wxyz` (so `euler`, `axisangle`, `xyaxes`, `zaxis`
        count) and written back as `quat`, the alternatives DELETED so the
        parser cannot see a stale one beside the new `quat`;
      * joint: `axis` rotated (a joint has no orientation of its own);
      * light: `dir` rotated;
      * geom / site with `fromto`: BOTH endpoints through the frame instead
        of pos/quat — the element's own frame is a function of them. ⚠ A
        `fromto` BOX/ELLIPSOID's roll about its axis is the canonical
        `mju_quatZ2Vec` of the rotated direction, where MuJoCo composes the
        frame quat with the canonical roll of the LOCAL direction; the two
        differ only in that roll, invisible to capsules and cylinders.
      * `childclass` on the frame: a child body/frame without `childclass`
        and a child element without `class` get it.
    """
    var out = String("")
    var scan = 0
    var n = inner.byte_length()
    while scan < n:
        var lt = inner.find("<", scan).or_else(-1)
        if lt == -1:
            out += String(inner[byte=scan:n])
            break
        out += String(inner[byte=scan:lt])
        # element name
        var ne = lt + 1
        while ne < n:
            var c = String(inner[byte = ne : ne + 1])
            if c == " " or c == ">" or c == "/" or c == "\n" or c == "\t":
                break
            ne += 1
        var ename = String(inner[byte = lt + 1 : ne])
        var elem_end = element_end(inner, ename, lt)
        var elem = String(inner[byte=lt:elem_end])
        var tag_end = elem.find(">").or_else(-1)
        var tag = String(elem[byte = 0 : tag_end + 1]) if tag_end != -1 else elem
        var new_tag = tag

        var fromto_s = _trim(_extract_attr(tag, "fromto"))
        if (ename == "geom" or ename == "site") and fromto_s.byte_length() > 0:
            var ft = _vec6(fromto_s)
            var a = _qrot(fq[0], fq[1], fq[2], fq[3], ft[0], ft[1], ft[2])
            var b = _qrot(fq[0], fq[1], fq[2], fq[3], ft[3], ft[4], ft[5])
            new_tag = _set_attr(
                new_tag, "fromto",
                _v3s(fpos[0] + a[0], fpos[1] + a[1], fpos[2] + a[2]) + " "
                + _v3s(fpos[0] + b[0], fpos[1] + b[1], fpos[2] + b[2]),
            )
        else:
            var cp = _vec3(_trim(_extract_attr(tag, "pos")), 0.0, 0.0, 0.0)
            var rp = _qrot(fq[0], fq[1], fq[2], fq[3], cp[0], cp[1], cp[2])
            new_tag = _set_attr(
                new_tag, "pos",
                _v3s(fpos[0] + rp[0], fpos[1] + rp[1], fpos[2] + rp[2]),
            )
            if ename == "joint":
                var ax = _vec3(_trim(_extract_attr(tag, "axis")), 0.0, 0.0, 1.0)
                var ra = _qrot(fq[0], fq[1], fq[2], fq[3], ax[0], ax[1], ax[2])
                new_tag = _set_attr(new_tag, "axis", _v3s(ra[0], ra[1], ra[2]))
            elif ename == "light":
                var dr = _vec3(_trim(_extract_attr(tag, "dir")), 0.0, 0.0, -1.0)
                var rd = _qrot(fq[0], fq[1], fq[2], fq[3], dr[0], dr[1], dr[2])
                new_tag = _set_attr(new_tag, "dir", _v3s(rd[0], rd[1], rd[2]))
            else:
                var cq = _orient_wxyz(tag, deg, seq)
                var nq = _qmul(
                    fq[0], fq[1], fq[2], fq[3], cq[0], cq[1], cq[2], cq[3]
                )
                new_tag = _set_attr(
                    new_tag, "quat",
                    _f(nq[0]) + " " + _f(nq[1]) + " " + _f(nq[2]) + " "
                    + _f(nq[3]),
                )
                new_tag = _del_attr(new_tag, "euler")
                new_tag = _del_attr(new_tag, "axisangle")
                new_tag = _del_attr(new_tag, "xyaxes")
                new_tag = _del_attr(new_tag, "zaxis")

        if fcc.byte_length() > 0:
            if ename == "body" or ename == "frame":
                if _trim(_extract_attr(tag, "childclass")).byte_length() == 0:
                    new_tag = _set_attr(new_tag, "childclass", fcc)
            elif _trim(_extract_attr(tag, "class")).byte_length() == 0:
                new_tag = _set_attr(new_tag, "class", fcc)

        out += new_tag
        if tag_end != -1:
            out += String(elem[byte = tag_end + 1 : elem.byte_length()])
        scan = elem_end
    return out^


def _set_attr(tag: String, attr: String, value: String) -> String:
    """Replace or insert `attr="value"` in an opening tag."""
    var needle = attr + '="'
    var at = -1
    var scan = 0
    while True:
        var f = tag.find(needle, scan).or_else(-1)
        if f == -1:
            break
        var ok = f == 0
        if not ok:
            var prev = String(tag[byte = f - 1 : f])
            ok = prev == " " or prev == "\t" or prev == "\n"
        if ok:
            at = f
            break
        scan = f + 1
    if at >= 0:
        var vs = at + needle.byte_length()
        var ve = tag.find('"', vs).or_else(-1)
        if ve != -1:
            return (
                String(tag[byte=0:vs]) + value
                + String(tag[byte = ve : tag.byte_length()])
            )
    # insert just before the closing `>` / `/>`
    var end = tag.byte_length() - 1
    while end > 0 and String(tag[byte = end : end + 1]) != ">":
        end -= 1
    var ins = end
    if ins >= 1 and String(tag[byte = ins - 1 : ins]) == "/":
        ins -= 1
    return (
        String(tag[byte=0:ins]) + " " + attr + '="' + value + '"'
        + String(tag[byte = ins : tag.byte_length()])
    )


def expand_frames(xml: String) -> String:
    """Replace every `<frame>` with its transformed children. Innermost first.

    ⚠ INNERMOST FIRST, because a nested frame's transform must be folded into
    its own children BEFORE the outer one folds into it — otherwise the outer
    frame lands on a `<frame>` tag, which carries no pose of its own to
    accumulate into, and the inner transform is lost entirely.
    """
    # The document's OWN units: a sub-model's frames are folded before its
    # angles are converted into the host's (see `expand_attach`), which is
    # what MuJoCo does too — each model compiles under its own `<compiler>`.
    var deg = (
        pi / 180.0
        if _default_angle(_last_compiler_attr(xml, "angle")) == "degree"
        else 1.0
    )
    var seq = _trim(_last_compiler_attr(xml, "eulerseq"))
    if seq.byte_length() == 0:
        seq = String("xyz")
    var out = xml
    var n_guard = 0
    while True:
        n_guard += 1
        if n_guard > 64:
            return out^
        # innermost = the LAST `<frame` whose content has no further `<frame`
        var at = -1
        var scan = 0
        while True:
            var f = _find_tag(out, "<frame", scan)
            if f == -1:
                break
            var e = element_end(out, String("frame"), f)
            var body = String(out[byte=f:e])
            if _find_tag(body, "<frame", 1) == -1:
                at = f
            scan = f + 1
            if at >= 0 and _find_tag(out, "<frame", scan) == -1:
                break
        if at == -1:
            return out^
        var end = element_end(out, String("frame"), at)
        var elem = String(out[byte=at:end])
        var tag_end = elem.find(">").or_else(-1)
        var tag = String(elem[byte = 0 : tag_end + 1]) if tag_end != -1 else elem
        var fpos = _vec3(_trim(_extract_attr(tag, "pos")), 0.0, 0.0, 0.0)
        var fq = _orient_wxyz(tag, deg, seq)
        var fcc = _trim(_extract_attr(tag, "childclass"))
        var inner = String("")
        if tag_end != -1 and not (
            tag_end >= 1 and String(elem[byte = tag_end - 1 : tag_end]) == "/"
        ):
            var close = elem.rfind("</frame").or_else(-1)
            if close != -1:
                inner = String(elem[byte = tag_end + 1 : close])
        out = (
            String(out[byte=0:at]) + _apply_frame(inner, fpos, fq, fcc, deg, seq)
            + String(out[byte = end : out.byte_length()])
        )


# ═══════════════════════════════════════════════════════════════════════════
# <attach> — splice a sub-model in, prefixed
# ═══════════════════════════════════════════════════════════════════════════


def _compiler_attr(xml: String, attr: String) -> String:
    """One attribute of the model's `<compiler>` tag, or "" if absent."""
    var t = _find_tag(xml, "<compiler", 0)
    if t == -1:
        return String("")
    var e = xml.find(">", t).or_else(-1)
    if e == -1:
        return String("")
    return _trim(_extract_attr(String(xml[byte = t : e + 1]), attr))


def _default_angle(a: String) -> String:
    """`<compiler angle>` with MuJoCo's default filled in.

    ⚠ THE DEFAULT IS `degree`, NOT `radian`, and that asymmetry is the whole
    reason this exists — every robot asset in this tree declares `radian`
    explicitly, so a composed host that declares nothing disagrees with all of
    them while looking neutral.
    """
    return String("degree") if a.byte_length() == 0 else a


def compiler_attr(xml: String, attr: String) -> String:
    """`_compiler_attr` under a public name, for callers that COMPOSE MJCF.

    ⚠ A COMPOSER NEEDS THIS, AND THE ABSENCE OF IT COST A FAMILY ITS ARM.
    `tasks/family.compose_family` writes a host scene that `<attach>`es assets;
    if the host declares no `<compiler angle>` MuJoCo reads it as DEGREE, and
    the guard in `expand_attach` below used to skip its check entirely because
    the host's attribute was empty. `so101_tabletop.xml` was written that way:
    every joint range in a `angle="radian"` arm came back 57x too tight and the
    arm could move +-1.9 degrees. The splice now CONVERTS a sub-model's angles
    into the host's units, so a composer no longer has to match them — but a
    composer that restates the base's angle keeps the scene readable as the
    asset was written, and that needs this reader, not a second one spelled
    slightly differently in another package.

    A wrapper rather than a rename because this file is shared: renaming a
    symbol another session may be editing is how in-flight work gets swept.
    """
    return _compiler_attr(xml, attr)


def _default_eulerseq(a: String) -> String:
    """`<compiler eulerseq>` with MuJoCo's default (`xyz`) filled in."""
    return String("xyz") if a.byte_length() == 0 else a


# ═══════════════════════════════════════════════════════════════════════════
# angle units — convert a sub-model's angles into the host's units
# ═══════════════════════════════════════════════════════════════════════════
#
# MuJoCo compiles each attached model under ITS OWN `<compiler angle>` and
# attaches the compiled result, so a `radian` asset in a `degree` scene is
# unremarkable there. A text splice reads the sub-model's numbers under the
# HOST's compiler, so the numbers have to change. Which numbers is exactly
# the set MuJoCo's own compiler scales by `degree` (user_objects.cc, 3.10.0):
#
#   `euler`        every component        (ResolveOrientation)
#   `axisangle`    the 4th component only (ResolveOrientation)
#   joint `range`  HINGE and BALL joints  (mjCJoint::Compile)
#   joint `ref`, `springref`  HINGE joints only
#
# and nothing else: `ctrlrange`, `fovy`, light `cutoff`, `polycoef` are never
# angle-converted. ⚠ THE JOINT ATTRIBUTES DEPEND ON THE JOINT'S TYPE, and the
# type is resolved through `class=`, the enclosing body's `childclass=`, the
# class's parents and the top-level `<default>` — a slide joint's `range` is
# in METRES and must not move. `_convert_joint_angles` resolves the type the
# way MuJoCo does and scales per joint; the `<default>` blocks are scaled
# under the type THEY resolve to, and a joint that inherits an attribute
# from a block of the other kind (a slide joint under a root default written
# for hinges) gets the attribute MATERIALISED on its own tag in the units its
# own type will be read with.


def _split_ws(s: String) -> List[String]:
    """Whitespace-separated tokens of an attribute value."""
    var parts = List[String]()
    var cur = String("")
    for i in range(s.byte_length()):
        var ch = String(s[byte = i : i + 1])
        if ch == " " or ch == "\t" or ch == "\n" or ch == "\r":
            if cur.byte_length() > 0:
                parts.append(cur)
                cur = String("")
        else:
            cur += ch
    if cur.byte_length() > 0:
        parts.append(cur)
    return parts^


def _scale_attr(xml: String, attr: String, factor: Float64, only: Int) -> String:
    """Multiply the numbers in every `attr="..."` of `xml` by `factor`.

    All components, or only component `only` when it is >= 0 (`axisangle`
    scales its angle and not its axis). Text-level, attribute by attribute,
    same separator rule as `_prefix_all`: the character before the name must
    be whitespace, or `ref="` also matches the tail of `springref="`.
    """
    var needle = attr + '="'
    var res = String("")
    var scan = 0
    var n = xml.byte_length()
    while True:
        var at = xml.find(needle, scan).or_else(-1)
        if at == -1:
            res += String(xml[byte=scan:n])
            return res^
        var ok = at == 0
        if not ok:
            var prev = String(xml[byte = at - 1 : at])
            ok = prev == " " or prev == "\t" or prev == "\n" or prev == "\r"
        var vs = at + needle.byte_length()
        var ve = xml.find('"', vs).or_else(-1)
        if not ok or ve == -1:
            res += String(xml[byte=scan:vs])
            scan = vs
            continue
        res += String(xml[byte=scan:vs])
        res += _scale_values(String(xml[byte=vs:ve]), factor, only)
        res += '"'
        scan = ve + 1


def _scale_values(value: String, factor: Float64, only: Int) -> String:
    """`"a b c"` with every number (or only component `only`) times `factor`."""
    var parts = _split_ws(value)
    var res = String("")
    for i in range(len(parts)):
        if i > 0:
            res += " "
        if only < 0 or i == only:
            res += _f(_parse_float(parts[i]) * factor)
        else:
            res += parts[i]
    return res^


def _joint_class_supplier(
    xml: String, cls: String, attr: String
) -> List[String]:
    """[class, value] of the `<joint>` default that supplies `attr` to `cls`.

    The class itself first, then its parents, then the top-level `<default>`
    (class ""). Both strings empty when nothing sets it.
    """
    var out = List[String]()
    var c = cls
    var n_guard = 0
    while n_guard < 64:
        n_guard += 1
        var v = _class_attr(xml, c, String("joint"), attr)
        if v.byte_length() > 0:
            out.append(c)
            out.append(v)
            return out^
        if c.byte_length() == 0:
            break
        c = _class_parent(xml, c)
    out.append(String(""))
    out.append(String(""))
    return out^


def _joint_type_of_class(xml: String, cls: String) -> String:
    """The joint type an element of class `cls` resolves to ("" = hinge)."""
    return _joint_class_supplier(xml, cls, String("type"))[1]


def _angular(jtype: String, attr: String) -> Bool:
    """Does MuJoCo scale this joint attribute by `<compiler angle>`?

    `range` on hinge AND ball; `ref` / `springref` on hinge only. An empty
    type is MuJoCo's default, hinge.
    """
    if jtype.byte_length() == 0 or jtype == "hinge":
        return True
    return jtype == "ball" and attr == "range"


def _scale_joint_tag(tag: String, jtype: String, factor: Float64) -> String:
    var out = tag
    for a in ["range", "ref", "springref"]:
        if _angular(jtype, String(a)):
            out = _scale_attr(out, String(a), factor, -1)
    return out^


def _convert_joint_angles(xml: String, factor: Float64) -> String:
    """Scale every `<joint>`'s angular attributes by `factor`, per its TYPE.

    One forward walk over the text with two stacks: the open `<default>`
    blocks (so a joint default knows which class it belongs to) and the open
    `<body>` elements (so a bare joint knows the `childclass` in force —
    which inherits down the tree until a body restates it).
    """
    var out = String("")
    var scan = 0
    var n = xml.byte_length()
    var dstack = List[String]()  # class of each open <default>
    var bstack = List[String]()  # childclass in force in each open <body>
    while True:
        var lt = xml.find("<", scan).or_else(-1)
        if lt == -1:
            out += String(xml[byte=scan:n])
            return out^
        var te = xml.find(">", lt).or_else(-1)
        if te == -1:
            out += String(xml[byte=scan:n])
            return out^
        var tag = String(xml[byte = lt : te + 1])
        var name = tag_name_at(xml, lt)
        var selfclose = te >= 1 and String(xml[byte = te - 1 : te]) == "/"
        if name.byte_length() == 0:
            if tag.startswith("</default"):
                if len(dstack) > 0:
                    _ = dstack.pop()
            elif tag.startswith("</body"):
                if len(bstack) > 0:
                    _ = bstack.pop()
        elif name == "default":
            if not selfclose:
                dstack.append(_trim(_extract_attr(tag, "class")))
        elif name == "body":
            if not selfclose:
                var cc = _trim(_extract_attr(tag, "childclass"))
                if cc.byte_length() == 0 and len(bstack) > 0:
                    cc = bstack[len(bstack) - 1]
                bstack.append(cc)
        elif name == "joint":
            var jtype = _trim(_extract_attr(tag, "type"))
            if len(dstack) > 0:
                # A joint DEFAULT: its type is its own, else its parents'.
                var cls = dstack[len(dstack) - 1]
                if jtype.byte_length() == 0 and cls.byte_length() > 0:
                    jtype = _joint_type_of_class(xml, _class_parent(xml, cls))
                tag = _scale_joint_tag(tag, jtype, factor)
            else:
                var cls = _trim(_extract_attr(tag, "class"))
                if cls.byte_length() == 0 and len(bstack) > 0:
                    cls = bstack[len(bstack) - 1]
                if jtype.byte_length() == 0:
                    jtype = _joint_type_of_class(xml, cls)
                tag = _scale_joint_tag(tag, jtype, factor)
                # ⚠ AN INHERITED ATTRIBUTE WAS SCALED UNDER THE BLOCK'S TYPE,
                # not this joint's. When the two disagree (a slide joint under
                # a root `<joint ref=>` written for hinges; a hinge in a slide
                # class with no range of its own), MuJoCo reads the raw value
                # under THIS joint's type — so write that value on the tag.
                for a in ["range", "ref", "springref"]:
                    if _extract_attr(tag, String(a)).byte_length() > 0:
                        continue
                    var sup = _joint_class_supplier(xml, cls, String(a))
                    if sup[1].byte_length() == 0:
                        continue
                    var block_type = _joint_type_of_class(xml, sup[0])
                    if _angular(block_type, String(a)) == _angular(
                        jtype, String(a)
                    ):
                        continue
                    var raw = sup[1]
                    if _angular(jtype, String(a)):
                        raw = _scale_values(raw, factor, -1)
                    tag = _set_attr(tag, String(a), raw)
        out += String(xml[byte=scan:lt]) + tag
        scan = te + 1


def _convert_angle_units(xml: String, factor: Float64) -> String:
    """A sub-model's angles, rewritten so the host's compiler reads them right.

    `factor` is 180/pi for a radian model entering a degree host, pi/180 the
    other way. See the block comment above for the attribute set.
    """
    var out = _scale_attr(xml, String("euler"), factor, -1)
    out = _scale_attr(out, String("axisangle"), factor, 3)
    return _convert_joint_angles(out, factor)


def _class_carriers() -> List[String]:
    """Elements that take a `class=` (MJCF), plus `body`, which takes
    `childclass=`. Sensors, `<exclude>`, textures and the rest take none."""
    var out = List[String]()
    for n in ["geom", "site", "joint", "camera", "light", "mesh", "material",
              "general", "motor", "position", "velocity", "intvelocity",
              "damper", "cylinder", "muscle", "adhesion", "spatial", "fixed",
              "connect", "weld", "distance", "flex", "pair"]:
        out.append(String(n))
    return out^


def _apply_default_class(inner: String, cls: String) -> String:
    """Give each DIRECT CHILD of `inner` the default class `cls` unless it
    names one: `childclass=` on a `<body>`, `class=` on the other carriers.

    An element that already carries one keeps it — its class sits UNDER
    `cls` after the wrap in `expand_attach`, so it inherits through it.
    """
    var carriers = _class_carriers()
    var out = String("")
    var scan = 0
    var n = inner.byte_length()
    while scan < n:
        var lt = inner.find("<", scan).or_else(-1)
        if lt == -1:
            out += String(inner[byte=scan:n])
            break
        out += String(inner[byte=scan:lt])
        var ename = tag_name_at(inner, lt)
        if ename.byte_length() == 0:
            # a comment or a stray close tag: copy through to its `>`
            var gt = inner.find(">", lt).or_else(-1)
            if gt == -1:
                out += String(inner[byte=lt:n])
                break
            out += String(inner[byte = lt : gt + 1])
            scan = gt + 1
            continue
        var elem_end = element_end(inner, ename, lt)
        var elem = String(inner[byte=lt:elem_end])
        var tag_end = elem.find(">").or_else(-1)
        var tag = String(elem[byte = 0 : tag_end + 1]) if tag_end != -1 else elem
        var attr = String("")
        if ename == "body":
            attr = String("childclass")
        else:
            for c in carriers:
                if c == ename:
                    attr = String("class")
        if attr.byte_length() > 0 and _trim(
            _extract_attr(tag, attr)
        ).byte_length() == 0:
            tag = _set_attr(tag, attr, cls)
        out += tag
        if tag_end != -1:
            out += String(elem[byte = tag_end + 1 : elem.byte_length()])
        scan = elem_end
    return out^


def _read(path: String) raises -> String:
    var f = open(path, "r")
    var t = f.read()
    f^.close()
    return t^


def _dirname(p: String) -> String:
    var cut = p.rfind("/").or_else(-1)
    return String(p[byte=0:cut]) if cut > 0 else String("")


def _named_body(worldbody: String, name: String) raises -> String:
    """The `<body name=...>` element, whole. `<attach body=...>`'s target."""
    var scan = 0
    while True:
        var b = _find_tag(worldbody, "<body", scan)
        if b == -1:
            raise Error(
                "physics3d: <attach body='" + name + "'> names no body in the"
                " sub-model."
            )
        var e = element_end(worldbody, String("body"), b)
        var tag_end = worldbody.find(">", b).or_else(-1)
        var tag = String(worldbody[byte = b : tag_end + 1])
        if _trim(_extract_attr(tag, "name")) == name:
            return String(worldbody[byte=b:e])
        scan = b + 1


def expand_attach(xml: String, base_dir: String, depth: Int = 0) raises -> String:
    """Splice every `<attach>`; returns flat MJCF the existing parser reads.

    ⚠ THE SUB-MODEL'S NON-WORLDBODY SECTIONS COME TOO, prefixed and re-based:
    its `<asset>`, `<default>`, `<actuator>`, `<tendon>`, `<equality>`,
    `<contact>` and `<sensor>`. Splicing only the bodies is the obvious
    mistake and gives a model that LOADS — the geoms are all there — with no
    actuators, no materials and no default classes, so the prop is grey and
    limp rather than absent. MuJoCo's own flattening carries all of them; see
    `mj_saveLastXML` output in the fixtures.
    """
    if _find_tag(xml, "<attach", 0) == -1:
        return xml
    if depth > 6:
        raise Error("physics3d: <attach> nested more than 6 deep — a cycle?")

    # ── the asset table `attach model=` resolves against ──────────────────
    var asset_sec = _extract_section_inner(xml, "asset")
    var mnames = List[String]()
    var mfiles = List[String]()
    var scan = 0
    while True:
        var t = _find_tag(asset_sec, "<model", scan)
        if t == -1:
            break
        var te = asset_sec.find(">", t).or_else(-1)
        if te == -1:
            break
        var tag = String(asset_sec[byte = t : te + 1])
        var mn = _trim(_extract_attr(tag, "name"))
        var mfile = _trim(_extract_attr(tag, "file"))
        if mn.byte_length() == 0 and mfile.byte_length() > 0:
            # ⚠⚠ A NAMELESS `<model file=>` IS NAMED BY THE FILE'S OWN
            # `<mujoco model="...">`, not by the file stem — the third
            # implicit-naming rule in MJCF and the one that reads least like
            # the others (`<mesh file="head.stl"/>` IS the stem). MuJoCo's
            # `humanoid100.xml` writes `<model file="humanoid.xml"/>` and then
            # `<attach model="Humanoid">`, which only resolves through
            # `<mujoco model="Humanoid">` inside that file.
            var mpath = mfile
            if not mfile.startswith("/") and base_dir.byte_length() > 0:
                mpath = base_dir + "/" + mfile
            try:
                var head = _read(mpath)
                var rt = _find_tag(head, "<mujoco", 0)
                if rt != -1:
                    var rte = head.find(">", rt).or_else(-1)
                    if rte != -1:
                        mn = _trim(_extract_attr(
                            String(head[byte = rt : rte + 1]), "model"
                        ))
            except:
                pass
            if mn.byte_length() == 0:
                mn = _file_stem(mfile)
        mnames.append(mn)
        mfiles.append(mfile)
        scan = te + 1

    var out = xml
    var extra = List[String]()
    var n_guard = 0
    while True:
        n_guard += 1
        if n_guard > 256:
            raise Error("physics3d: too many <attach> elements (>256).")
        var at = _find_tag(out, "<attach", 0)
        if at == -1:
            break
        var te = out.find(">", at).or_else(-1)
        if te == -1:
            raise Error("physics3d: unterminated <attach> tag.")
        var end = element_end(out, String("attach"), at)
        var tag = String(out[byte = at : te + 1])
        var mdl = _trim(_extract_attr(tag, "model"))
        var body = _trim(_extract_attr(tag, "body"))
        var prefix = _trim(_extract_attr(tag, "prefix"))
        # ⚠ AUD-13 (docs/PHYSICS3D_MUJOCO_312_AUDIT.md). `frame=` attaches
        # ONLY that frame's subtree (3.11); this splice has no notion of
        # it and would bring the whole sub-worldbody in — extra bodies,
        # not an approximation.
        if _trim(_extract_attr(tag, "frame")).byte_length() > 0:
            raise Error(
                "physics3d: AUD-13 — <attach frame=\"...\"> is not modelled;"
                " only <attach body=...> and a whole-model attach are."
                " Attaching by frame would splice the entire sub-model."
                " See docs/PHYSICS3D_MUJOCO_312_AUDIT.md."
            )

        var file = String("")
        for i in range(len(mnames)):
            if mnames[i] == mdl:
                file = mfiles[i]
        if file.byte_length() == 0:
            raise Error(
                "physics3d: <attach model='" + mdl + "'> — no <asset><model"
                " name='" + mdl + "' file=...> declares it."
            )
        var path = file
        if not file.startswith("/") and base_dir.byte_length() > 0:
            path = base_dir + "/" + file
        var sub_dir = _dirname(path)

        # ⚠ THE SUB-MODEL IS EXPANDED FIRST — it may itself attach or include.
        var sub = _normalize_freejoint(
            _strip_wrapper(_strip_xml_comments(
                resolve_includes(_read(path), sub_dir)
            ))
        )
        sub = expand_attach(sub, sub_dir, depth + 1)
        sub = expand_frames(sub)

        # ⚠⚠ `<option>` / `<compiler>` / `<keyframe>` FROM THE BASE ONLY.
        # A prop carrying `<option timestep=...>` would silently retune the
        # ROBOT's physics, and N instances of a keyframed asset give N
        # keyframes each sized to the whole model — loading `c1_home` moves
        # c2. Both verified on MuJoCo 3.10.0. Raising beats a diagnostic
        # nobody reads, because the wrong outcome is a model that runs.
        for sec in ["option", "keyframe"]:
            if _find_tag(sub, "<" + String(sec), 0) != -1:
                # ⚠⚠ A WARNING, AND IT USED TO BE A REFUSAL. Dropping these is
                # right — an attached `<option>` would retune the whole
                # scene's physics and N instances of a keyframed asset give N
                # keyframes each sized to the whole model. But MuJoCo does the
                # same thing and only WARNS ("Attach conflict ... policy is
                # 'warning'", measured on 3.10.0 loading `hammock.xml`), so
                # refusing was being stricter than the reference — and it cost
                # four of MuJoCo's own sample models, which are attach-heavy.
                # Being stricter than the oracle is not free: a model it
                # accepts and we refuse reads as the MODEL being broken.
                print(
                    "Warning: attached model '", mdl, "' declares <",
                    String(sec), ">, which is DROPPED — singletons and",
                    " keyframes come from the base model only. MuJoCo warns",
                    " here too.",
                    sep="",
                )

        # ⚠⚠ `<compiler>` IS NOT DROPPED, ITS UNITS ARE CONVERTED. Nearly
        # every model declares one, and the attribute that matters is
        # `angle`: it governs how the SUB-MODEL's OWN numbers are read. After
        # the splice the HOST's compiler applies, so a `radian` model's text
        # inside a `degree` scene would have every joint range and euler read
        # 57x too small. MuJoCo cannot hit this — it compiles each model
        # separately and attaches the RESULT — so the splice has to do what
        # its compiler would: scale the sub-model's angles into the host's
        # units (`_convert_angle_units`, the exact attribute set MuJoCo's
        # compiler scales). This used to REFUSE, and the refusal cost
        # `iit_softfoot` (a radian foot in a scene that says nothing) one
        # board row and two gates.
        #
        # ⚠⚠ AN ABSENT `angle` IS NOT "NO OPINION", IT IS `degree`. This
        # comparison required BOTH sides to be present for one commit, and a
        # host with no `<compiler>` therefore skipped the check entirely —
        # while MuJoCo read that same host as DEGREE and our splice then
        # reinterpreted every radian in the sub-model. `so101_tabletop.xml`
        # was exactly that file: `robot_shoulder_pan` came out +-0.0335 rad
        # instead of +-1.9199, the arm could move +-1.9 DEGREES, and nbody /
        # njnt / nq / nv / ngeom were all correct. Defaulting both sides is
        # what makes the absent case comparable at all.
        #
        # ⚠ `_last_compiler_attr`, NOT the first tag: an included file may
        # carry the `<compiler angle>` and the host's own tag only `meshdir`.
        var sub_angle = _default_angle(_last_compiler_attr(sub, "angle"))
        var host_angle = _default_angle(_last_compiler_attr(xml, "angle"))
        var sub_seq = _default_eulerseq(_last_compiler_attr(sub, "eulerseq"))
        var host_seq = _default_eulerseq(_last_compiler_attr(xml, "eulerseq"))
        if sub_seq != host_seq:
            # An euler triple only converts to a quaternion under ONE
            # sequence; rewriting it for another is a job for the compiler,
            # not a text splice. No model in the tree does this.
            raise Error(
                "physics3d: attached model '" + mdl + "' uses <compiler"
                " eulerseq='" + sub_seq + "'> while the scene uses '"
                + host_seq + "'. A text splice would read its euler angles"
                " in the scene's sequence. Set both to the same."
            )
        if sub_angle != host_angle:
            var factor = (180.0 / pi) if sub_angle == "radian" else (pi / 180.0)
            sub = _convert_angle_units(sub, factor)
        # ⚠ `meshdir` / `assetdir` FOLD INTO THE REBASE, and must: after the
        # splice the HOST's compiler applies, so a sub-model whose paths are
        # `meshdir`-relative would resolve against the wrong directory and its
        # meshes would silently vanish.
        #
        # ⚠⚠ THE PREFIX IS RELATIVE TO THE HOST'S BASE, NOT TO THE CWD. It
        # used to be `sub_dir`, which already contains `base_dir` — and
        # `full_parser` prefixes `base_dir` itself, so every attached mesh
        # came out as `base/base/...`. Measured on `iit_softfoot`: all ten of
        # its meshes resolved to nothing and the model drew as bare sites,
        # exactly the shape `_rebase_files` exists to prevent. Same doubling
        # the studio's prop writer had.
        var sub_assets_dir = _dirname(file)
        var md = _compiler_attr(sub, "meshdir")
        if md.byte_length() == 0:
            md = _compiler_attr(sub, "assetdir")
        if md.byte_length() > 0 and not md.startswith("/"):
            sub_assets_dir = (
                sub_assets_dir + "/" + md
                if sub_assets_dir.byte_length() > 0 else md
            )
        elif md.byte_length() > 0:
            sub_assets_dir = md

        var sub_prefixed = _rebase_files(
            _prefix_all(sub, prefix), sub_assets_dir
        )
        var sub_world = _extract_section_inner(sub_prefixed, "worldbody")
        var spliced = sub_world
        if body.byte_length() > 0:
            spliced = _named_body(sub_world, prefix + body)

        # ⚠⚠ THE SUB-MODEL'S ROOT `<default>` IS ITS OWN, NOT THE SCENE'S.
        # MuJoCo attaches a model's default tree as a class named
        # `<prefix>main` under the host's root (user_model.cc, `operator+=`
        # on `mjCDef`; `mj_saveLastXML` prints exactly that), and the
        # attached elements inherit from it. Merging the root block's text
        # into the host's root gave the sub-model's `<geom euler>` to the
        # scene's FLOOR — measured on the angle-units fixture — and would
        # hand a scene's `<geom condim>` to every attached robot. So the
        # block is wrapped as `<default class="<prefix>main">` and every
        # top-level element of the splice that names no class is pointed
        # at it (`childclass=` on bodies, which inherits down the tree).
        # ⚠ What still leaks is the OTHER direction: a class nested under
        # the host's root inherits the host's root attributes in a text
        # model, where MuJoCo's attached tree does not. No scene in the
        # tree attaches under a root `<default>` that sets anything.
        var sub_defaults = _extract_section_inner(sub_prefixed, "default")
        var has_defaults = _trim(sub_defaults).byte_length() > 0
        var main_cls = prefix + "main"
        if has_defaults:
            spliced = _apply_default_class(spliced, main_cls)
            extra.append(
                '<default><default class="' + main_cls + '">' + sub_defaults
                + "</default></default>"
            )

        # Everything that is not the worldbody rides along.
        for sec in ["asset", "actuator", "tendon", "equality", "contact",
                    "sensor"]:
            var inner = _extract_section_inner(sub_prefixed, String(sec))
            if _trim(inner).byte_length() > 0:
                if has_defaults:
                    inner = _apply_default_class(inner, main_cls)
                extra.append(
                    "<" + String(sec) + ">" + inner + "</" + String(sec) + ">"
                )

        out = (
            String(out[byte=0:at]) + spliced
            + String(out[byte = end : out.byte_length()])
        )

    if len(extra) == 0:
        return out^
    # ⚠ MERGED, NOT CONCATENATED. `merge_mjcf` is what folds two `<asset>`s
    # into one and keeps the singleton rules; pasting a second `<asset>` block
    # into the host would be a second section the parser reads once.
    var host = "<mujoco>" + out + "</mujoco>"
    var add = String("<mujoco>")
    for e in extra:
        add += e
    add += "</mujoco>"
    return merge_mjcf(host, add)


def _refuse_generators(xml: String) raises:
    """`<replicate>`, `<composite>` and `<flexcomp>` GENERATE bodies. Refuse them
    (but for the `<flexcomp>` forms `parser/flexcomp.mojo` compiles, which
    `expand_mjcf` has already turned into their bodies by the time this runs).

    ⚠⚠ ALL THREE WERE SILENTLY IGNORED, and the failure has no other symptom.
    `<replicate count="100">` wraps a body and asks for a HUNDRED of it; the
    text walk saw an unknown element, walked its children once, and produced
    ONE. MuJoCo's `humanoid100.xml` builds 117 bodies that way and we built 5.
    `<composite>` and `<flexcomp>` are worse — they generate from a
    description, so there are no child bodies to walk at all: MuJoCo's
    `hammock.xml` is 112 bodies, 96 of them an 11x9 `<flexcomp>` grid, and we
    built 16 and called it loaded.

    A model that runs while missing 85% of itself is the exact shape this
    parser has been bitten by all along (a dropped `<tendon>`, a capped mesh
    table, an `<attach>` that vanished). Refusing NAMES the feature; ignoring
    names nothing.

    ⚠ NOTHING IN MENAGERIE OR IN OUR OWN ASSETS USES ANY OF THEM — measured:
    0 files each in `references/mujoco_menagerie-main` and outside `.pixi`.
    Every file affected is one of MuJoCo's own samples, which is why this
    could sit here unnoticed.
    ⚠ THE SCAN ITSELF IS `generator_elements`, so the studio's diagnostics
    panel and this refusal cannot disagree about what counts as a generator.
    A panel that said "clean" while the loader refused the model would be
    worse than no panel.
    """
    var found = generator_elements(xml)
    if len(found) > 0:
        raise Error(
            "physics3d: " + found[0] + " is not supported. It"
            " GENERATES bodies, and this parser would build only the ones"
            " written out — a model missing most of itself, with no other"
            " symptom."
        )


def generator_elements(xml: String) -> List[String]:
    """Which body-GENERATING elements this text contains, as `<tag>` strings.

    Split out of `_refuse_generators` so the loader (which raises) and
    `studio.validate` (which reports) read the same document the same way.
    """
    var found = List[String]()
    for tag in ["replicate", "composite", "flexcomp"]:
        if _find_tag(xml, "<" + String(tag), 0) != -1:
            # A `<flexcomp>` the loader compiles (`parser/flexcomp.mojo`: a
            # volume grid, interpolated) is not a refusal; every other form
            # still is, and `read_flexcomps` is the one reading of which.
            if String(tag) == "flexcomp":
                var compiled = True
                try:
                    _ = read_flexcomps(xml)
                except:
                    compiled = False
                if compiled:
                    continue
            found.append("<" + String(tag) + ">")
    return found^


def _expand_composed(xml: String, base_dir: String) raises -> String:
    """`<include>` -> `<attach>` -> `<frame>`: the text with its
    `<flexcomp>` elements still in it."""
    var pre = expand_attach(resolve_includes(xml, base_dir), base_dir)
    # MuJoCo folds the enclosing frames' poses into the flexcomp's; the
    # frame expansion here does not know the element
    if _find_tag(pre, "<flexcomp", 0) != -1 and flexcomp_inside(pre, String("frame")):
        raise Error(
            "physics3d: a <flexcomp> inside a <frame> is not supported (give"
            " the flexcomp its own pos)."
        )
    return expand_frames(pre)


def flexcomps_of_mjcf(xml: String, base_dir: String) raises -> List[FlexcompSpec]:
    """The `<flexcomp>` elements of a model, as the loader compiles them:
    read from the same text `expand_mjcf` generates their node bodies from.
    `flex/loader.add_flexes` builds the flexes from these."""
    return read_flexcomps(_expand_composed(xml, base_dir))


def expand_mjcf(xml: String, base_dir: String) raises -> String:
    """`<include>` -> `<attach>` -> `<frame>`, in that order. The entry point.

    ⚠ THE ORDER IS FORCED. An include may bring an `<attach>`; an attach
    splices bodies that a `<frame>` must then transform. Running frames first
    would fold a transform into an `<attach/>` tag, which has no pose to
    accumulate into and vanishes with it.
    """
    # `<flexcomp>` LAST: its node bodies are generated from the element as
    # the includes, attaches and frames left it (`_expand_composed`), and a
    # form that is not compiled raises there with its own reason.
    var flat = expand_flexcomps(_expand_composed(xml, base_dir))
    # ⚠ AFTER THE EXPANSION, not before: a generator can arrive inside an
    # included or attached sub-model, and that is exactly the case where
    # nobody would think to look for one.
    _refuse_generators(flat)
    # ⚠ ONLY WHEN SOMETHING WAS ACTUALLY COMPOSED. A plain single-file model
    # goes through untouched, and validating it here would turn this into a
    # second opinion on `full_parser`'s own name resolution — a different job,
    # with its own false positives on the attributes MuJoCo lets dangle.
    if "<attach" in xml or "<include" in xml:
        check_references(flat)
    return flat^


# ═══════════════════════════════════════════════════════════════════════════
# post-expand validation — the other half of the prefixing contract
# ═══════════════════════════════════════════════════════════════════════════


def _attr_values(xml: String, attr: String) -> List[String]:
    """Every value of `attr` in the document, in order.

    Same separator rule as `_prefix_all`: the character before the attribute
    must be whitespace or the start of the text, or `body=` also matches the
    tail of `refbody=`.
    """
    var out = List[String]()
    var needle = attr + '="'
    var scan = 0
    while True:
        var at = xml.find(needle, scan).or_else(-1)
        if at == -1:
            return out^
        var ok = at == 0
        if not ok:
            var prev = String(xml[byte = at - 1 : at])
            ok = prev == " " or prev == "\t" or prev == "\n" or prev == "\r"
        var vs = at + needle.byte_length()
        var ve = xml.find('"', vs).or_else(-1)
        if ve == -1:
            return out^
        if ok:
            out.append(String(xml[byte=vs:ve]))
        scan = ve + 1


def _strip_default_blocks(xml: String) -> String:
    """`xml` with every `<default>...</default>` block removed.

    ⚠⚠ MuJoCo RESOLVES A DEFAULT'S NAME REFERENCES AT THE POINT OF USE, not
    where they are written, so an unresolvable name inside a `<default>` is
    NOT an error when every element inheriting it overrides that attribute.
    Measured, because I had guessed a different rule first:

        <default class="vis"><geom material="does_not_exist"/></default>
        <geom class="vis" material="real"/>          -> LOADS, material=real

    Menagerie's `trossen_wxai` is exactly this: `<default class="left/visual">`
    names `trossen_material` while the asset is `left/trossen_material`, and
    every geom in that class passes `material=` explicitly. MuJoCo loads it;
    `check_references` refused it.

    ⚠ THE COVERAGE THIS GIVES UP is a dangling name in a default that IS
    inherited — MuJoCo catches that one at load. Being STRICTER than the
    reference is not free: it costs real models, and a check that refuses what
    MuJoCo accepts gets read as the model being broken.
    """
    var out = String("")
    var scan = 0
    var n = xml.byte_length()
    while True:
        var d = _find_tag(xml, "<default", scan)
        if d == -1:
            break
        var de = xml.find(">", d).or_else(-1)
        if de == -1:
            break
        # `<default/>` opens nothing.
        if String(xml[byte = de - 1 : de]) == "/":
            out += String(xml[byte=scan : de + 1])
            scan = de + 1
            continue
        var depth = 1
        var walk = de + 1
        while depth > 0:
            var nxt = _find_tag(xml, "<default", walk)
            var cls = xml.find("</default>", walk).or_else(-1)
            if cls == -1:
                break
            if nxt != -1 and nxt < cls:
                var ne = xml.find(">", nxt).or_else(-1)
                if ne == -1:
                    break
                if String(xml[byte = ne - 1 : ne]) != "/":
                    depth += 1
                walk = ne + 1
            else:
                depth -= 1
                walk = cls + 10
        out += String(xml[byte=scan:d])
        scan = walk
    out += String(xml[byte=scan:n])
    return out^


def check_references(xml: String) raises:
    """Every name REFERENCE in `xml` must name something declared in it.

    ⚠ THE SCAN IS `dangling_references`; this wrapper only decides that a
    dangling reference is FATAL for the loader. `studio.validate` calls the
    same scan and decides it is a red marker instead, which is the whole
    reason the two are separate functions and not two implementations.
    """
    var bad = dangling_references(xml)
    if len(bad) > 0:
        var msg = String(
            "physics3d: expansion left "
        ) + String(len(bad)) + " DANGLING name reference(s). A prefixer that"
        msg += " misses an attribute produces a model that LOADS and is wrong"
        msg += " — an actuator with an unresolved joint= applies zero force"
        msg += " and raises nothing. Offenders:"
        for i in range(len(bad)):
            if i >= 8:
                msg += " ... and " + String(len(bad) - 8) + " more"
                break
            msg += " " + bad[i]
        raise Error(msg)


# =============================================================================
# Names, WITH THE KIND THAT DECLARED THEM
# =============================================================================


def tag_name_at(xml: String, lt: Int) -> String:
    """The element name at a `<`, e.g. `body` — "" if this is not an open tag.

    Close tags, comments and declarations all start with `<` and none of them
    is an element.
    """
    var n = xml.byte_length()
    var i = lt + 1
    if i >= n:
        return String("")
    var c = String(xml[byte = i : i + 1])
    if c == "/" or c == "!" or c == "?":
        return String("")
    var j = i
    while j < n:
        var ch = String(xml[byte = j : j + 1])
        if (ch == " " or ch == ">" or ch == "/" or ch == "\n" or ch == "\t"
                or ch == "\r"):
            break
        j += 1
    return String(xml[byte=i:j])


def decl_kind(tag: String) -> String:
    """Which NAMESPACE an element's `name=` declares into.

    ⚠ THE TAG IS NOT THE KIND for two families. Every actuator element
    (`<motor>`, `<position>`, `<general>`, …) declares an ACTUATOR name, and
    both `<spatial>` and `<fixed>` declare a TENDON name. Mapping tag to kind
    literally would make `joint="x"` look unsatisfied while `<motor name="x">`
    sat right there — which is the opposite of the bug this exists to catch.
    """
    if tag == "freejoint":
        return String("joint")
    for a in ["motor", "position", "velocity", "general", "cylinder",
              "muscle", "intvelocity", "damper", "adhesion"]:
        if tag == String(a):
            return String("actuator")
    if tag == "spatial" or tag == "fixed":
        return String("tendon")
    return tag


def attr_kind(attr: String) -> String:
    """Which namespace a REFERENCE attribute reads from — "" for "any".

    ⚠⚠ "" IS THE SAFE ANSWER FOR AN ATTRIBUTE NOT LISTED HERE, and it means
    the old kind-blind behaviour: satisfied by a declaration of any kind. A
    wrong entry would make `check_references` refuse models that load, so an
    attribute is added here only when its namespace is known.
    """
    for a in ["joint", "joint1", "joint2", "jointinparent"]:
        if attr == String(a):
            return String("joint")
    for a in ["body", "body1", "body2"]:
        if attr == String(a):
            return String("body")
    for a in ["site", "site1", "site2", "refsite", "sidesite", "cranksite",
              "slidersite"]:
        if attr == String(a):
            return String("site")
    for a in ["geom", "geom1", "geom2"]:
        if attr == String(a):
            return String("geom")
    for a in ["tendon", "tendon1", "tendon2"]:
        if attr == String(a):
            return String("tendon")
    for a in ["mesh", "material", "texture", "hfield", "skin", "actuator",
              "sensor"]:
        if attr == String(a):
            return String(a)
    return String("")


struct NameTable(Movable):
    """Every declared name, beside the namespace it was declared in."""

    var names: List[String]
    var kinds: List[String]

    def __init__(out self, var names: List[String], var kinds: List[String]):
        self.names = names^
        self.kinds = kinds^

    def has(self, name: String, kind: String) -> Bool:
        """Is `name` declared? In `kind`, or in ANY namespace when kind is ""."""
        for i in range(len(self.names)):
            if self.names[i] != name:
                continue
            if kind.byte_length() == 0 or self.kinds[i] == kind:
                return True
        return False


def name_table(xml: String) -> NameTable:
    """Walk every element and record `name=` against its namespace.

    ⚠ `<default class="X">` DECLARES with `class=`, the one element in MJCF
    that does, and it is recorded under the `class` namespace so a `class=`
    reference resolves and nothing else does.

    ⚠ AN ASSET WITH NO `name=` STILL DECLARES ONE — MuJoCo names it after the
    file STEM. Omitting that called 307 references dangling across 43 of the
    57 Menagerie scenes.

    ⚠⚠ COMMENTS ARE SKIPPED, AND THAT IS NOT COSMETIC. A commented-out
    `<body name="arm">` DECLARED `arm` here until the structural-edit gate
    caught it: deleting the real body left `<exclude body1="arm">` looking
    satisfied by the comment, so nothing pruned it and `full_parser` then
    refused the document. Commenting a body out is completely ordinary in a
    hand-written MJCF.
    """
    var names = List[String]()
    var kinds = List[String]()
    var pos = 0
    var n = xml.byte_length()
    while pos < n:
        var lt = xml.find("<", pos).or_else(-1)
        if lt == -1:
            break
        if lt + 4 <= n and String(xml[byte = lt : lt + 4]) == "<!--":
            var ce = xml.find("-->", lt).or_else(-1)
            pos = (ce + 3) if ce != -1 else n
            continue
        var tag = tag_name_at(xml, lt)
        if tag.byte_length() == 0:
            pos = lt + 1
            continue
        var e = xml.find(">", lt).or_else(-1)
        if e == -1:
            break
        var el = String(xml[byte = lt : e + 1])
        pos = e + 1
        if tag == "default":
            var c = _trim(_extract_attr(el, "class"))
            if c.byte_length() > 0:
                names.append(c)
                kinds.append(String("class"))
            continue
        var nm = _trim(_extract_attr(el, "name"))
        if nm.byte_length() > 0:
            names.append(nm)
            kinds.append(decl_kind(tag))
            continue
        # The nameless asset takes the file stem.
        for asset in ["mesh", "texture", "hfield", "skin"]:
            if tag != String(asset):
                continue
            var fl = _trim(_extract_attr(el, "file"))
            if fl.byte_length() > 0:
                names.append(_file_stem(fl))
                kinds.append(String(asset))
    return NameTable(names^, kinds^)


def dangling_references(xml: String) -> List[String]:
    """Every name reference in `xml` that names nothing it declares.

    ⚠⚠ THIS EXISTS BECAUSE `full_parser`'s BEHAVIOUR IS MIXED, and the silent
    paths are exactly the ones a prefixer breaks. Measured (§3.2 of the plan):

        <contact><pair> geom1/geom2   RAISES, naming the geom
        <equality> joint names        RAISES
        actuator joint=               **SILENT** — joint_id = -1, and
                                      `_fill_actuator_transmission` has no
                                      else, so trn_n = 0: an actuator that
                                      applies ZERO FORCE, with no diagnostic
        <equality> body1/body2        **SILENT** -1 into the record
        <contact><exclude>            **SILENTLY SKIPPED**

    and the actuator case is unfixable downstream, because `-1` is a LEGAL
    sentinel there ("no joint transmission"), so nothing after the parser can
    tell an unresolved name from a tendon transmission. A prefixer that misses
    one attribute therefore produces a limp robot and no error.

    ⇒ validate HERE, where the rewrite happened and the name is still in hand.

    ## ⚠⚠⚠ THE CHECK IS KIND-AWARE, AND IT HAS TO BE

    It was not, and `structure.delete_body` found what that costs.
    `half_cheetah.xml` writes

        <body name="bthigh"><joint name="bthigh"/><geom name="bthigh"/></body>
        <motor name="bthigh" joint="bthigh"/>

    — one name, four namespaces, which MuJoCo allows. Delete the body and the
    motor is orphaned; but the kind-blind scan asked only "is `bthigh`
    declared ANYWHERE", and **the orphaned motor's own `name=` answered yes**.
    The document reported clean and `full_parser` then refused it. An element
    keeping its own reference alive is not a case anyone reasons about, so it
    is checked instead.

    ⚠ AN UNMAPPED ATTRIBUTE FALLS BACK TO "any kind" (`attr_kind` returns "").
    Being stricter than MuJoCo would refuse working models; the map grows only
    when a namespace is known.

    ⚠ `target=` ON A CAMERA IS EXEMPT. `full_parser` resolves it to -1 with a
    documented, deliberate degradation, so a model that names a missing
    target is one MuJoCo also accepts.
    """
    # ⚠ COMMENT-STRIPPED ON BOTH SIDES. A commented-out element neither
    # declares nor references, and treating it as either is a silent wrong
    # answer in opposite directions — see `name_table`.
    var live = _strip_xml_comments(xml)
    var table = name_table(live)

    # ⚠ REFERENCES ARE READ FROM THE DOCUMENT WITHOUT ITS `<default>` BLOCKS —
    # see `_strip_default_blocks`. The table above reads the FULL text,
    # because a `<default class="X">` is the one element that declares.
    var ref_text = _strip_default_blocks(live)

    var bad = List[String]()
    for attr in _ref_attrs():
        # `name` DECLARES; `target` is the documented exemption.
        if attr == "name" or attr == "target":
            continue
        var kind = attr_kind(attr)
        if attr == "class" or attr == "childclass":
            kind = String("class")
        for v in _attr_values(ref_text, attr):
            if v.byte_length() == 0:
                continue
            if not table.has(v, kind):
                bad.append(attr + "='" + v + "'")

    return bad^
