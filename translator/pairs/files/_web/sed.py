"""A small GNU sed for the browser translator: the mode steps `sed -e SCRIPT ...` and
`sed [-E] -f FILE` (jpn->qgb punctuation and sentence case), run in Pyodide like the pairs'
own Python steps (web/build_modes.py maps sed steps here).

Supported: s/RE/REPLACEMENT/FLAGS commands (one per -e, or per line of a -f file; # comments
and blank lines), any delimiter, flag g; BRE (default) or ERE (-E, -r); in the replacement
\\1..\\9, &, \\n and GNU's case conversions \\U \\L \\E \\u \\l. Anything else (addresses,
other commands, other flags, POSIX classes) raises, so an unsupported script fails loudly
instead of translating differently from the native sed. Lines are processed one at a time
without their newline, as sed does; a missing final newline is kept missing.
"""
import re
import sys


def split_s(cmd):
    """'s/a/b/g' -> (re, replacement, flags)."""
    if len(cmd) < 2 or cmd[0] != "s":
        raise ValueError(f"sed.py: only s commands are supported: {cmd!r}")
    d, parts, buf, i = cmd[1], [], [], 2
    while i < len(cmd):
        c = cmd[i]
        if c == "\\" and i + 1 < len(cmd):
            buf.append(cmd[i:i + 2])     # keep the escape; a "\<delim>" is the delimiter itself
            i += 2
            continue
        if c == d:
            parts.append("".join(buf).replace("\\" + d, d) if d not in "\\" else "".join(buf))
            buf = []
            if len(parts) == 2:
                flags = cmd[i + 1:].strip().rstrip(";").strip()
                if flags not in ("", "g"):
                    raise ValueError(f"sed.py: unsupported flags {flags!r} in {cmd!r}")
                return parts[0], parts[1], flags
        else:
            buf.append(c)
        i += 1
    raise ValueError(f"sed.py: unterminated s command: {cmd!r}")


def bracket(s, i):
    """POSIX bracket expression starting at s[i] == '[' -> (Python class, index after it)."""
    j = i + 1
    neg = j < len(s) and s[j] == "^"
    if neg:
        j += 1
    items = []
    if j < len(s) and s[j] == "]":          # a ']' first is literal
        items.append("\\]")
        j += 1
    while j < len(s) and s[j] != "]":
        c = s[j]
        if c == "[" and j + 1 < len(s) and s[j + 1] in ":.=":
            raise ValueError("sed.py: POSIX classes in brackets are not supported")
        items.append("\\" + c if c in "\\[]^" else c)   # backslash is literal inside brackets
        j += 1
    if j >= len(s):
        raise ValueError(f"sed.py: unterminated bracket expression in {s!r}")
    return "[" + ("^" if neg else "") + "".join(items) + "]", j + 1


def translate(rx, ere):
    """POSIX BRE/ERE (GNU flavour) -> Python regular expression."""
    out, i, n = [], 0, len(rx)
    while i < n:
        c = rx[i]
        if c == "[":
            cls, i = bracket(rx, i)
            out.append(cls)
            continue
        if c == "\\" and i + 1 < n:
            e = rx[i + 1]
            i += 2
            if not ere and e in "(){}|+?":
                out.append(e)                       # BRE \( \) \{ \} \| \+ \? are operators
            elif e == "n":
                out.append("\\n")
            elif e in "wWsSb" or e.isdigit():
                out.append("\\" + e)
            else:
                out.append(re.escape(e))            # \. \* \[ \$ \^ \/ ... are literals
            continue
        if not ere and c in "(){}|+?":
            out.append("\\" + c)                    # literal in a BRE
        elif c == "^" and not (i == 0 or (out and out[-1] in ("(", "|"))) and not ere:
            out.append("\\^")                       # BRE: ^ is an anchor only at the start
        elif c == "$" and not ere and not (i == n - 1 or rx[i + 1:i + 3] in ("\\)", "\\|")):
            out.append("\\$")                       # BRE: $ is an anchor only at the end
        else:
            out.append(c)
        i += 1
    return "".join(out)


def replacer(rep):
    """sed replacement text -> function(match) -> str."""
    parts, i = [], 0                                # ("lit", s) | ("grp", n) | ("case", c)
    while i < len(rep):
        c = rep[i]
        if c == "\\" and i + 1 < len(rep):
            e = rep[i + 1]
            i += 2
            if e.isdigit():
                parts.append(("grp", int(e)))
            elif e in "ULEul":
                parts.append(("case", e))
            elif e == "n":
                parts.append(("lit", "\n"))
            else:
                parts.append(("lit", e))
            continue
        parts.append(("grp", 0) if c == "&" else ("lit", c))
        i += 1

    def apply(m):
        out, mode, once = [], None, None
        for kind, v in parts:
            if kind == "case":
                if v in "UL":
                    mode = v
                elif v == "E":
                    mode = once = None
                else:
                    once = v
                continue
            s = (m.group(v) or "") if kind == "grp" else v
            if not s:
                continue
            if mode == "U":
                s = s.upper()
            elif mode == "L":
                s = s.lower()
            if once:
                s = (s[0].upper() if once == "u" else s[0].lower()) + s[1:]
                once = None
            out.append(s)
        return "".join(out)
    return apply


def parse_args(argv):
    ere, cmds, i = False, [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("-E", "-r"):
            ere = True
        elif a == "-e":
            cmds.append(argv[i + 1])
            i += 1
        elif a == "-f":
            with open(argv[i + 1], encoding="utf-8") as f:
                cmds += [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]
            i += 1
        elif not cmds and not a.startswith("-"):
            cmds.append(a)                          # sed 'script'
        else:
            raise ValueError(f"sed.py: unsupported argument {a!r}")
        i += 1
    rules = []
    for cmd in cmds:
        rx, rep, flags = split_s(cmd)
        rules.append((re.compile(translate(rx, ere)), replacer(rep), 0 if flags == "g" else 1))
    return rules


def main():
    rules = parse_args(sys.argv[1:])
    data = sys.stdin.read()
    lines = data.split("\n")
    out = []
    for line in lines:
        for rx, rep, count in rules:
            line = rx.sub(rep, line, count=count)
        out.append(line)
    sys.stdout.write("\n".join(out))


main()
