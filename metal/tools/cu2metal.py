#!/usr/bin/env python3
"""cu2metal.py: translate upstream's CUDA sources to Metal host code and MSL.

    cu2metal.py --out DIR [--define NAME[=VALUE]] [--api gpuSimple.h]
                [--only kFoo,kBar] FILE...

For every FILE it writes
    DIR/<FILE>         the host code: double -> gsReal, launches -> GS_LAUNCH,
                       kernels -> their argument structs
    DIR/<FILE>.msl     prelude + device code, for reading
    DIR/<FILE>.msl.cpp the same as an embedded string (a gsmLibrary)
The files are one unit: each may use the declarations of the others. With --only, just
the named kernels are translated and DIR/<FILE> holds only their argument
structs (for a file whose rest is not supported yet).

Anything it does not recognise in device code is an error with file and line.
Standard library only. Part of gpuSimpleFoam (GPL v3, see the LICENSE file).
"""

import argparse
import re
import sys
from pathlib import Path

# ------------------------------------------------------------------- tables

#: helpers and built-ins that metal/prelude/gsPrelude.metal defines by hand
PRELUDE = {
    "warpSum", "blockAdd", "blockAdd2", "blockAddN", "warpAddN", "jStop",
    "atomicAdd", "atomicMax",
    "atomicCAS", "__shfl_down_sync", "__shfl_sync", "__syncthreads",
    "__dmul_rn", "__dsub_rn", "__dadd_rn", "__double2float_rn",
    "__double_as_longlong", "__longlong_as_double",
}
#: these need the kernel's threadgroup array and reduction buffer:
#: blockAdd(...) -> gsm_blockAddDet(gsm_tg, gsm_red, gsm_rslot, ...)
PRELUDE_TG = {"blockAdd", "blockAdd2", "blockAddN", "warpAddN"}
#: a function that uses one of these keeps a gsReal's bits in its 64-bit
#: integers (atomicMax on the bits of a non-negative double): they become 32-bit
BITS = {"__double_as_longlong", "__longlong_as_double"}
#: kernels that cannot exist on Metal and do nothing here
STUB_KERNELS = {
    "kKeepWarm": "reads NVIDIA's global timer in assembly to keep the card's clock up",
}

#: Loops over the faces of a cell and over a row of the scalar AMG's matrices. Each
#: entry takes two or three loads that depend on each other, and the compiler issues
#: those of the next entry only after them: written out for several entries at a time
#: the loads overlap. The order of the additions, and so every result, stays. A loop
#: with a branch in it is left alone: the loads do not move across it.
UNROLL = re.compile(r"int(\w+)=((?:m\.)?cfStart\[(\w+)\]);\1<((?:m\.)?cfStart\[\3\+1\]);\1\+\+")
UNROLL_FACES = (4, 2, 1)
UNROLL_ROW = (8, 4, 2, 1)
ROW_LOOP = "for (int j_ = 0; j_ < w_; j_++) { const int k = b_ + 32*j_; body }"

#: constants that no float holds -> OpenFOAM's single-precision counterpart
#: (floatScalar.H); others out of range fall to VGREAT or VSMALL
CONSTANTS = {
    "1e300": "1e37", "1e-300": "1e-37",
    "2.2250738585072014e-308": "1e-37",      # DBL_MIN -> VSMALL
    "1.4916681462400413e-154": "1e-18",      # its square root -> ROOTVSMALL
    "2.220446049250313e-16": "1.1920929e-7", # DBL_EPSILON -> FLT_EPSILON
}
#: constants that fit a float but mean "relative to double round-off"
RELATIVE_CONSTANTS = {
    ("kInvertDense", "1e-12"): "1e-6",
    ("Solver", "1e-12"): "1e-6",             # invertCoarsestHost, the same test
}

TYPES = {
    "void", "bool", "char", "short", "int", "long", "unsigned", "float",
    "double", "size_t", "gsReal", "uint", "ulong", "float4",
}
FORBIDDEN = {
    "asm", "volatile", "new", "delete", "throw", "try", "std", "goto", "static",
    "dynamic_cast", "virtual", "thrust",
}
CUDA_WORDS = {"__global__", "__device__", "__shared__", "__host__", "__constant__"}


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- tokenizer

class Tok:
    __slots__ = ("kind", "text", "line")

    def __init__(self, kind, text, line):
        self.kind, self.text, self.line = kind, text, line

    def __repr__(self):
        return f"{self.kind}:{self.text!r}@{self.line}"


LEX = re.compile(
    r"(?P<ws>(?:[ \t\r\f\v]|\\\n)+)|(?P<nl>\n)"
    r"|(?P<comment>//[^\n]*|/\*.*?\*/)"
    r"|(?P<str>\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')"
    r"|(?P<num>0[xX][0-9a-fA-F]+[uUlL]*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[fFuUlL]*)"
    r"|(?P<id>[A-Za-z_]\w*)"
    r"|(?P<op><<<|>>>|<<=|>>=|<<|>>|->|::|\+\+|--|&&|\|\||[-+*/%&|^=!<>]=|\#\#|[^\w\s])",
    re.S)
PP = re.compile(r"[ \t]*#(?:[^\n\\]|\\\n|\\.)*")


def lex(text, name, line=1, pp=True):
    out, i, bol = [], 0, True
    while i < len(text):
        m = PP.match(text, i) if pp and bol else None
        if m:
            kind = "pp"
        else:
            m = LEX.match(text, i)
            if not m:
                raise Unsupported(f"{name}:{line}: cannot read {text[i:i+20]!r}")
            kind = m.lastgroup
        t = m.group(0)
        out.append(Tok(kind, t, line))
        line += t.count("\n")
        bol = kind == "nl" or (bol and kind in ("ws", "comment"))
        i = m.end()
    return out


BLANK = {"ws", "nl", "comment"}


def text_of(toks):
    return "".join(t.text for t in toks)


def newlines(toks):
    return "\n"*sum(t.text.count("\n") for t in toks)


def step(toks, i, d=1):
    """Index of the next (d=1) or previous (d=-1) significant token, or None"""
    i += d
    while 0 <= i < len(toks):
        if toks[i].kind not in BLANK:
            return i
        i += d
    return None


PAIR = {"(": ")", "[": "]", "{": "}"}


def match(toks, i, name):
    """Index of the bracket that closes toks[i]"""
    stack = []
    for j in range(i, len(toks)):
        t = toks[j].text if toks[j].kind == "op" else ""
        if t in PAIR:
            stack.append(PAIR[t])
        elif t in (")", "]", "}"):
            if stack.pop() != t:
                break
            if not stack:
                return j
    raise Unsupported(f"{name}:{toks[i].line}: unbalanced {toks[i].text!r}")


def split_commas(toks):
    """Split at commas outside brackets"""
    parts, cur, depth = [], [], 0
    for t in toks:
        if t.kind == "op":
            depth += (t.text in PAIR) - (t.text in (")", "]", "}"))
            if t.text == "," and depth == 0:
                parts.append(cur)
                cur = []
                continue
        cur.append(t)
    if parts or any(t.kind not in BLANK for t in cur):
        parts.append(cur)
    return parts


def written_out(q, end, body, chunks):
    """body(o) for q, q + 1, ... < end, chunks[0] of them at a time and the rest
    in the smaller chunks (each half of the one before)"""
    out = []
    for n, u in enumerate(chunks):
        head = f"for (; {q} + {u} <= {end}; {q} += {u})" if n == 0 else f"if ({q} + {u} <= {end})"
        out.append(f"{head} {{ {' '.join(body(o, n + o == 0) for o in range(u))}"
                   f"{f' {q} += {u};' if n else ''} }}")
    return " ".join(out)


# ------------------------------------------------------------- conditionals

def resolve_conditionals(toks, defines, name):
    """Evaluate every #if; drop dead code and the directives, keep the lines"""
    defs = dict(defines)
    # an include guard counts as not defined
    pps = [t for t in toks if t.kind == "pp"]
    guards = set()
    for a, b in zip(pps, pps[1:]):
        m = re.match(r"\s*#\s*ifndef\s+(\w+)", a.text)
        if m and re.match(r"\s*#\s*define\s+" + m.group(1) + r"\b", b.text):
            guards.add(m.group(1))

    def evaluate(expr, line):
        def known(n):
            if n not in defs and n not in guards and n not in local:
                raise Unsupported(
                    f"{name}:{line}: #if depends on {n}: pass --define {n}=... or --define {n}= (undefined)")
            return defs.get(n)
        e = re.sub(r"defined\s*(?:\(\s*(\w+)\s*\)|(\w+))",
                   lambda m: "1" if known(m.group(1) or m.group(2)) is not None else "0", expr)
        e = re.sub(r"[A-Za-z_]\w*", lambda m: known(m.group(0)) or "0", e)
        e = e.replace("&&", " and ").replace("||", " or ")
        e = re.sub(r"!(?!=)", " not ", e)
        if not re.fullmatch(r"[\d\s()<>=!+\-*/%a-z]*", e):
            raise Unsupported(f"{name}:{line}: cannot evaluate #if {expr}")
        return bool(eval(e, {"__builtins__": {}}))

    # names this file itself may define are known to be undefined before that
    local = set(re.findall(r"#\s*define\s+(\w+)", text_of(pps)))
    out, stack = [], []      # stack: [live now, a branch was taken, parent live]
    for t in toks:
        live = all(s[0] for s in stack)
        if t.kind == "pp":
            m = re.match(r"\s*#\s*(\w+)\s*(.*)", re.sub(r"//.*|/\*.*?\*/", "", t.text), re.S)
            d, rest = m.group(1), m.group(2).replace("\\\n", " ").strip()
            if d in ("if", "ifdef", "ifndef"):
                if live:
                    e = {"if": rest, "ifdef": f"defined({rest})", "ifndef": f"!defined({rest})"}[d]
                    v = evaluate(e, t.line)
                else:
                    v = False
                stack.append([v, v or not live])
            elif d == "elif":
                s = stack[-1]
                outer = all(x[0] for x in stack[:-1])
                s[0] = outer and not s[1] and evaluate(rest, t.line)
                s[1] = s[1] or s[0]
            elif d == "else":
                s = stack[-1]
                s[0], s[1] = not s[1], True
            elif d == "endif":
                stack.pop()
            elif live:
                if d == "define":
                    m2 = re.match(r"(\w+)(\(?)\s*(.*)", rest, re.S)
                    defs[m2.group(1)] = m2.group(3) if not m2.group(2) else ""
                elif d == "undef":
                    defs.pop(rest, None)
                out.append(t)
                continue
            out.append(Tok("ws", newlines([t]), t.line))
        elif live:
            out.append(t)
        else:
            out.append(Tok("ws", newlines([t]), t.line))
    if stack:
        raise Unsupported(f"{name}: unterminated #if")
    return out


# ------------------------------------------------------ top-level declarations

class Item:
    """A top-level declaration: kind is kernel, helper, struct, const, macro or host"""

    def __init__(self, kind, name, toks, file):
        self.kind, self.name, self.toks, self.file = kind, name, toks, file
        self.line = next((t.line for t in toks if t.kind not in BLANK), toks[0].line)
        self.template = None    # template parameters of a kernel
        self.values = []        # and the values it is launched with
        self.bits = any(t.text in BITS for t in toks)
        self.shared = []        # a helper's __shared__ arrays: (type, name, size)
        self.ctx = []           # the thread indices a helper reads
        self.tparam = None      # and its template parameter


def split_items(toks, file):
    items, i, start = [], 0, 0

    def add(kind, name, a, b):
        items.append(Item(kind, name, toks[a:b], file))

    while i < len(toks):
        t = toks[i]
        if t.kind in BLANK or (t.text == ";" and t.kind == "op"):
            i += 1
            continue
        if start < i:
            add("host", None, start, i)
            start = i
        if t.kind == "pp":
            m = re.match(r"\s*#\s*define\s+(\w+)", t.text)
            i += 1
            add("macro" if m else "host", m.group(1) if m else None, start, i)
            start = i
            continue
        if t.text == "}":                       # closes a namespace
            i += 1
            add("host", None, start, i)
            start = i
            continue
        # one declaration: up to ; or a closing } of a body
        j, head = i, []
        while True:
            if j >= len(toks):
                raise Unsupported(f"{file}:{t.line}: declaration does not end")
            u = toks[j]
            if u.kind not in BLANK:
                head.append(u.text)
            if u.kind == "op" and u.text in ("(", "["):
                j = match(toks, j, file)
            elif u.kind == "op" and u.text == "{":
                first = head[0]
                if first == "namespace" or head[:2] == ["extern", '"C"']:
                    j += 1
                    break                       # descend: its contents are top level
                j = match(toks, j, file)
                k = step(toks, j)
                if k is not None and toks[k].text == ";":
                    j = k + 1
                    break
                if "=" not in head and not (first in ("struct", "class", "union", "enum", "typedef")):
                    j += 1
                    break                       # a function body
            elif u.kind == "op" and u.text == ";":
                j += 1
                break
            j += 1
        words = [x for x in toks[i:j] if x.kind not in BLANK]
        head = [x.text for x in words]
        brace = head.index("{") if "{" in head else len(head)
        if "__global__" in head[:brace] or "__device__" in head[:brace]:
            kind = "kernel" if "__global__" in head[:brace] else "helper"
            p = head.index("(", head.index("__global__" if kind == "kernel" else "__device__"))
            name = head[p - 1]
        elif head[0] == "struct" and brace < len(head) and re.match(r"\w+$", head[1]):
            kind, name = "struct", head[1]
        elif head[:2] == ["typedef", "struct"] and brace < len(head):
            kind, name = "struct", head[-2]     # C's typedef struct { } name;
        elif head[0] == "enum" and brace < len(head):
            kind, name = "enum", head[1] if brace == 2 else None
        elif head[0] == "const" and "=" in head and "*" not in head and "[" not in head \
                and head[1] in TYPES | {"unsigned"}:
            kind, name = "const", head[head.index("=") - 1]
        else:
            kind, name = "host", None
        add(kind, name, i, j)
        start = i = j
    if start < len(toks):
        add("host", None, start, len(toks))
    return items


# ------------------------------------------------------------- token rewriting

def is_float_literal(t):
    return t.kind == "num" and not t.text.lower().startswith("0x") \
        and re.search(r"[.eE]", t.text) is not None


class Translator:

    def __init__(self, prelude, defines, rename=None, log=print):
        self.prelude, self.defines, self.log = prelude, defines, log
        self.rename = rename or {}
        self.api = None          # the API header whose symbols are renamed
        self.known = {}          # declarations by name, of every file parsed
        self.types = set(TYPES)
        self.parsed = {}         # file -> its items
        self.launched = []       # (kernel, template values, file, line)

    def find(self, name, file):
        """The declaration of name that file sees, or None"""
        c = self.known.get(name, [])
        same = [x for x in c if x.file == file]
        if same or not c:
            return same[-1] if same else None
        text = {"".join(t.text for t in x.toks if t.kind not in BLANK) for x in c}
        if len(text) > 1:
            self.err(file, 0, f"{name} is declared differently in {c[0].file}:{c[0].line} "
                              f"and {c[1].file}:{c[1].line}")
        return c[0]

    def err(self, file, line, what):
        raise Unsupported(f"{file}:{line}: {what}")

    # -------- both sides

    def constant(self, t, file, where):
        """Replace a floating literal that single precision cannot represent"""
        key = t.text.rstrip("fFlL")
        new = RELATIVE_CONSTANTS.get((where, key)) or CONSTANTS.get(key)
        if not new:
            v = abs(float(key))
            if v > 3.4028234e38:
                new = "1e37"
            elif v != 0 and v < 1.17549435e-38:
                new = "1e-37"
            else:
                return t.text
        self.log(f"constant: {file}:{t.line}: {t.text} -> {new} in {where or 'host code'}")
        return new

    # -------- device side

    def is_type(self, toks, i):
        """Whether the token before i ends a type name (for * and &)"""
        j = step(toks, i, -1)
        if j is not None and toks[j].text == "const":
            j = step(toks, j, -1)
        return j is not None and toks[j].kind == "id" and toks[j].text in self.types

    def device(self, toks, item):
        """MSL text of device tokens"""
        out, depth = [], 0
        file, func = item.file, item.name
        i = 0
        while i < len(toks):
            t = toks[i]
            s = t.text
            if t.kind == "comment":
                s = newlines([t]) or " "
            elif t.kind == "pp":
                self.err(file, t.line, f"preprocessor line inside {func}")
            elif t.kind == "num" and is_float_literal(t):
                s = self.constant(t, file, func)
            elif t.kind == "id":
                if s in FORBIDDEN or s.startswith("cuda") or s in ("__host__", "__constant__"):
                    self.err(file, t.line, f"'{s}' in device code ({func})")
                if s.startswith("__") and s not in PRELUDE and s not in CUDA_WORDS:
                    self.err(file, t.line, f"unknown built-in '{s}' ({func}): add it to the prelude and to PRELUDE")
                nx = step(toks, i)
                if nx is not None and toks[nx].text == "::" and s not in self.types:
                    # MSL output is flat: a namespace qualifier names nothing there
                    i = nx + 1
                    continue
                if s == "double":
                    s = "gsReal"
                elif s in ("long", "unsigned"):
                    # [unsigned] long [long] -> ulong / long
                    j, words = i, []
                    while j is not None and toks[j].text in ("unsigned", "long", "int"):
                        words.append(j)
                        j = step(toks, j)
                    names = [toks[k].text for k in words]
                    if "long" in names:
                        s = ("u" if "unsigned" in names else "") + ("int" if item.bits else "long")
                        i = words[-1]
                elif s == "__shared__":
                    if item.kind != "kernel" or depth != 1:
                        self.err(file, t.line, f"__shared__ outside a kernel's top scope ({func}): replace the helper in the prelude")
                    s = "threadgroup"
                elif s == "__device__":
                    s = ""
            elif t.kind == "op":
                if s in ("{", "}"):
                    depth += 1 if s == "{" else -1
                elif s == "*":
                    j = step(toks, i, -1)
                    prev = toks[j].text if j is not None else ""
                    # in "T *a, *b" the first qualifier covers both
                    if self.is_type(toks, i):
                        k = step(toks, i)
                        while k is not None and toks[k].text in ("const", "*"):
                            k = step(toks, k)
                        nm = toks[k].text if k is not None else ""
                        s = " device*"
                        b = step(toks, j, -1) if j is not None else None
                        if b is not None and toks[b].kind == "raw":
                            s = "*"
                    elif j is not None and toks[j].kind == "id":
                        # Name * x at the start of a statement declares x
                        b = step(toks, j, -1)
                        if b is None or toks[b].text in (";", "{", "}", "const"):
                            self.err(file, t.line, f"unknown type '{prev}' in {func}")
                elif s == "&" and self.is_type(toks, i):
                    s = " thread&"
                elif s in ("<<<", ">>>"):
                    self.err(file, t.line, f"launch inside device code ({func})")
            out.append(s)
            i += 1
        return "".join(out)

    def params(self, toks, item):
        """[(declaration tokens without default, name, default tokens or None)]"""
        res = []
        for p in split_commas(toks):
            p = [t for t in p if t.kind != "comment"]
            eq = next((k for k, t in enumerate(p) if t.text == "="), None)
            decl, default = (p, None) if eq is None else (p[:eq], p[eq + 1:])
            sig = [t for t in decl if t.kind not in BLANK]
            if len(sig) < 2 or sig[-1].kind != "id" or sig[-1].text in self.types:
                self.err(item.file, sig[0].line if sig else item.line,
                         f"cannot read a parameter of {item.name}: {text_of(p).strip()}")
            if any(t.text == "&" for t in sig):
                self.err(item.file, sig[0].line, f"reference parameter of kernel {item.name}")
            res.append((decl, sig[-1].text, default))
        if not res:
            self.err(item.file, item.line, f"kernel {item.name} takes no arguments")
        return res

    def kernel_parts(self, item):
        t = item.toks
        g = next(k for k, x in enumerate(t) if x.text == "__global__")
        p = next(k for k in range(g, len(t)) if t[k].text == "(")
        q = match(t, p, item.file)
        b = step(t, q)
        if b is None or t[b].text != "{":
            self.err(item.file, item.line, f"kernel {item.name} has no body")
        if item.name in STUB_KERNELS:
            params = [x for x in t[p + 1:q] if x.text != "volatile"]
            return params, [Tok("op", "{", t[b].line), Tok("op", "}", t[b].line)]
        if [x.text for x in t[g + 1:p] if x.kind not in BLANK] != ["void", item.name]:
            self.err(item.file, item.line, f"cannot read the signature of kernel {item.name}")
        before = [x.text for x in t[:g] if x.kind not in BLANK]
        if before and before[0] == "template":
            tp = re.fullmatch(r"template < ((?:(?:int|bool) \w+ ?,? ?)+)>", " ".join(before))
            if not tp:
                self.err(item.file, item.line, f"template parameters of {item.name}: only int and bool")
            item.template = [x.split()[1] for x in tp.group(1).split(",")]
        elif before not in ([], ["static"]):
            self.err(item.file, item.line, f"'{' '.join(before)}' before kernel {item.name}")
        return t[p + 1:q], t[b:]

    @staticmethod
    def member(decl):
        """A parameter as a struct member: without its own const"""
        sig = [k for k, t in enumerate(decl) if t.kind not in BLANK]
        pointer = any(decl[k].text == "*" for k in sig)
        drop = set()
        if not pointer:
            drop = {k for k in sig if decl[k].text == "const"}
        elif decl[sig[-2]].text == "const":
            drop = {sig[-2]}
        return [t for k, t in enumerate(decl) if k not in drop]

    def names(self, item):
        if item.kind == "kernel" and item.template:
            return [(f"{item.name}_{'_'.join(v)}", v) for v in item.values]
        return [(item.name, ())]

    def expand(self, toks, item):
        """Give calls of reductions and of helpers with __shared__ arrays their
        threadgroup memory: (new tokens, declarations for the kernel's top)"""
        out, decls, i = [], [], 0
        ends = {}               # index of a closing parenthesis -> text before it
        rows = any(t.text == "GSAMG_ROW" for t in toks)
        while i < len(toks):
            t = toks[i]
            if i in ends:
                out.append(Tok("raw", ends[i], t.line))
            h = self.find(t.text, item.file) if t.kind == "id" and t.text not in PRELUDE else None
            if t.kind == "id" and (t.text in PRELUDE_TG or (h and (h.shared or h.ctx))) and h is not item:
                if item.kind != "kernel":
                    self.err(item.file, t.line, f"{t.text} needs threadgroup memory and is called "
                             f"from helper {item.name}: replace the helper in the prelude")
                a, targ = step(toks, i), None
                if toks[a].text == "<":
                    e = a
                    while toks[e].text != ">":
                        e += 1
                    targ = text_of(toks[a + 1:e]).strip()
                    a = step(toks, e)
                if toks[a].text != "(":
                    self.err(item.file, t.line, f"cannot read the call of {t.text}")
                if t.text in PRELUDE_TG:
                    out.append(Tok("id", "gsm_" + t.text + "Det", t.line))
                    out += toks[i + 1:a + 1]
                    out.append(Tok("raw", "gsm_tg, gsm_red, gsm_rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, ", t.line))
                    if rows:            # the row's place in the sum, not the thread's
                        ends[match(toks, a, item.file)] = ", gsm_at"
                else:
                    extra = "".join(f", {n}" for n in h.ctx)
                    for ty, nm, size in h.shared:
                        if h.tparam:
                            size = re.sub(rf"\b{h.tparam}\b", f"({targ})", size)
                        v = f"gsm_{t.text}{len(decls)}_{nm}"
                        decls.append(f"threadgroup {ty} {v}[{size}];")
                        extra += f", {v}"
                    ends[match(toks, a, item.file)] = extra
                    out += toks[i:a + 1]
                i = a + 1
                continue
            out.append(t)
            i += 1
        return out, decls

    def unroll(self, toks, item):
        """The UNROLL loops, written out"""
        out, i = [], 0
        while i < len(toks):
            t = toks[i]
            m = None
            if t.kind == "id" and t.text == "for":
                a = step(toks, i)
                b = match(toks, a, item.file)
                m = UNROLL.fullmatch("".join(x.text for x in toks[a + 1:b] if x.kind not in BLANK))
            if not m:
                out.append(t)
                i += 1
                continue
            s = step(toks, b)
            e = match(toks, s, item.file) if toks[s].text == "{" else \
                next(k for k in range(s, len(toks)) if toks[k].text == ";")
            body = toks[s:e + 1]
            calls = [self.find(x.text, item.file) for x in body if x.kind == "id" and x.text not in PRELUDE]
            if any(x.text == "if" for y in [body] + [h.toks for h in calls if h and h.kind == "helper"] for x in y):
                out += toks[i:e + 1]
                i = e + 1
                continue
            # the first copy keeps the line numbers
            flat = [Tok("ws", " ", x.line) if x.kind in BLANK else x for x in body]
            q, start, end = m.group(1), m.group(2), m.group(4)
            copies = []

            def copy(o, first):
                copies.append(body if first else flat)
                return f"{{ const int {q} = gsm_q + {o}; \0 }}"
            text = written_out("gsm_q", "gsm_e", copy, UNROLL_FACES).split("\0")
            out.append(Tok("op", "{", t.line))
            out.append(Tok("raw", f" int gsm_q = {start}; const int gsm_e = {end}; {text[0]}", t.line))
            out.append(Tok("ws", newlines(toks[i:s]) or " ", t.line))
            for k, c in enumerate(copies):
                out += c
                out.append(Tok("raw", text[k + 1], t.line))
            out.append(Tok("op", "}", t.line))
            i = e + 1
        return out

    def merge_sums(self, toks, item):
        """blockAdd(a, p); blockAdd(b, p + 1); -> one gsm_blockSums: they share a barrier.
        At most 4, for which the threadgroup array always has room, of one array."""
        out, i, last = [], 0, "{"
        while i < len(toks):
            sums, base, end, k = [], None, i, i
            while last in (";", "{", "}") and len(sums) < 4 and toks[k].kind == "id" and toks[k].text == "blockAdd":
                a = step(toks, k)
                b = match(toks, a, item.file)
                v, p = ("".join(" " if x.kind in BLANK else x.text for x in arg).strip() for arg in split_commas(toks[a + 1:b]))
                array = re.match(r"&?\s*(\w+)", p)
                if not array or base not in (None, array[1]):
                    break
                base = array[1]
                sums.append((v, p))
                end = step(toks, b) + 1
                k = step(toks, end - 1)
            if len(sums) < 2:
                if toks[i].kind not in BLANK:
                    last = toks[i].text
                out.append(toks[i])
                i += 1
                continue
            n = len(sums)
            out += lex(
                f"{{ const double gsm_v[{n}] = {{{', '.join(f'double({v})' for v, _ in sums)}}}; "
                f"const int gsm_i[{n}] = {{{', '.join(f'int(({p}) - {base})' for _, p in sums)}}}; "
                f"blockAddN<{n}>(gsm_v, {base}, gsm_i); }}", item.file, toks[i].line)
            out.append(Tok("ws", newlines(toks[i:end]) or " ", toks[i].line))
            i, last = end, ";"
        return out

    # MSL pointers carry an address space (device memory, or a thread's own
    # arrays). A kernel's parameters are device memory; everywhere else the
    # compiler deduces it.

    def local_pointers(self, toks):
        """T* p = ...; -> auto p = ...;"""
        sig = [k for k, t in enumerate(toks) if t.kind not in BLANK]
        drop, auto = set(), set()
        for n, k in enumerate(sig):
            if toks[k].text != "*" or toks[k].kind != "op":
                continue
            m = n + 1
            while m < len(sig) and toks[sig[m]].text == "const":
                m += 1
            if m + 1 >= len(sig) or toks[sig[m]].kind != "id" or toks[sig[m + 1]].text != "=":
                continue
            a = n - 1
            while a >= 0 and toks[sig[a]].kind == "id" and (
                    toks[sig[a]].text in self.types or toks[sig[a]].text in ("const", "unsigned", "long")):
                a -= 1
            if a == n - 1 or (a >= 0 and toks[sig[a]].text not in (";", "{", "}", "(")):
                continue
            # T *p = a, *q = b; stays as it is
            e, depth, more = m + 2, 0, False
            while e < len(sig) and (toks[sig[e]].text != ";" or depth):
                depth += (toks[sig[e]].text in ("(", "[", "{")) - (toks[sig[e]].text in (")", "]", "}"))
                more |= toks[sig[e]].text == "," and not depth
                e += 1
            if more:
                continue
            drop.update(sig[a + 1:n] + sig[n + 1:m])
            auto.add(k)
        return [Tok("raw", "auto ", t.line) if k in auto else t
                for k, t in enumerate(toks) if k not in drop]

    def pointer_params(self, toks, item):
        """A helper's pointer parameters, and T (&v)[N], become template parameters"""
        p = next(k for k, t in enumerate(toks) if t.text == "(")
        q = match(toks, p, item.file)
        new, n = [], 0
        for part in split_commas(toks[p + 1:q]):
            w = [t for t in part if t.kind not in BLANK]
            text = [t.text for t in w]
            if "(" in text and text[text.index("(") + 1] == "&":
                part = [Tok("raw", f"gsmP{n} {text[text.index('&') + 1]} ", w[0].line)]
                n += 1
            elif "*" in text and "(" not in text and "&" not in text:
                eq = text.index("=") if "=" in text else len(w)
                part = [Tok("raw", f"gsmP{n} {text[eq - 1]} ", w[0].line)] + w[eq:]
                n += 1
            new += ([Tok("op", ",", part[0].line)] if new else []) + part
        if not n:
            return toks
        names = ", ".join(f"class gsmP{k}" for k in range(n))
        head = toks[:p]
        t0 = next((k for k, t in enumerate(head) if t.kind not in BLANK), None)
        if t0 is not None and head[t0].text == "template":
            g = next(k for k, t in enumerate(head) if t.text == ">")
            head = head[:g] + [Tok("raw", ", " + names, head[g].line)] + head[g:]
        else:
            head = [Tok("raw", f"template<{names}> ", toks[0].line)] + head
        return head + [toks[p]] + new + toks[q:]

    def msl_kernel(self, item):
        ptoks, body = self.kernel_parts(item)
        ps = self.params(ptoks, item)
        used = {t.text for t in body if t.kind == "id"}
        reduces = bool(used & PRELUDE_TG)
        # room for the values of the largest reduction (gsm_blockSums)
        size = "512"
        for n in re.findall(r"\b(?:blockAddN|warpAddN)\s*<([^>]+)>", text_of(body)):
            if not (n.isdigit() and 128*int(n) <= 512):
                size = f"(128*({n}) > {size} ? 128*({n}) : {size})"
        body, decls = self.expand(self.local_pointers(self.unroll(self.merge_sums(body, item), item)), item)
        out = []
        red_arg = ", device GsmRedBuf& gsm_red [[buffer(1)]]" if reduces else ""
        for name, values in self.names(item):
            out.append(f"struct {name}_Args\n{{\n")
            for decl, _, _ in ps:
                out.append(f"    {self.device(self.member(decl), item).strip()};\n")
            out.append(f"}};\nkernel void {name}(constant {name}_Args& gsmA [[buffer(0)]]{red_arg}, GSM_KERNEL_PARAMS)\n{{\n")
            for n, v in zip(item.template or (), values):
                out.append(f"    enum {{ {n} = {v} }};\n")
            if reduces:
                out.append(f"    threadgroup float2 gsm_tg[{size}];\n")
                out.append("    uint gsm_rslot = 0;\n")
            out += [f"    {d}\n" for d in decls]
            for decl, pn, _ in ps:
                out.append(f"    {self.device(decl, item).strip()} = gsmA.{pn};\n")
            out.append(f'#line {body[0].line} "{item.file}"\n')
            kbody = self.device(body, item)[1:]
            if "GSAMG_ROW" in used:
                # the rows are sorted by length in every block (gsmRow in the prelude)
                m = re.search(r"GSAMG_ROW\(\s*(\w+)\s*,", kbody)
                kbody, nrow = re.subn(
                    rf"const int {m[1]} = (blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x);",
                    lambda q: f"const int gsm_p = {q[1]}, {m[1]} = gsmRow(gsm_p, col); "
                              f"const uint gsm_at = {m[1]} & 255;", kbody)
                if nrow != 1:
                    self.err(item.file, item.line, "the row of a GSAMG_ROW kernel is not its thread's index")
            if name == "kUFaces":
                pat = re.compile(
                    r"gsReal\s+sd\[3\];\s*"
                    r"sDotDev2T\(m\.Sf\s*\+\s*3\*f,\s*Gf,\s*sd\);\s*"
                    r"for\s*\(int\s+j\s*=\s*0;\s*j\s*<\s*3;\s*j\+\+\)\s*e\[j\]\s*\+=\s*nuf\*sd\[j\];"
                )
                kbody, nrep = pat.subn(
                    "\n#if !defined(GSM_CELL_DIVDEVTAU) || GSM_CELL_DIVDEVTAU\n"
                    "    gsReal sdO[3], sdN[3]; "
                    "sDotDev2T(m.Sf + 3*f, G + 9*o, sdO); "
                    "sDotDev2T(m.Sf + 3*f, G + 9*n, sdN); "
                    "for (int j = 0; j < 3; j++) e[j] += wf*nuO*sdO[j] + (1.0 - wf)*nuN*sdN[j];\n"
                    "#else\n"
                    "    gsReal sd[3]; sDotDev2T(m.Sf + 3*f, Gf, sd); "
                    "for (int j = 0; j < 3; j++) e[j] += nuf*sd[j];\n"
                    "#endif",
                    kbody, count=1)
                if nrep != 1:
                    self.err(item.file, item.line, "kUFaces divDevTau pattern changed upstream")
            out.append(kbody + "\n")
        return "".join(out)

    def msl_struct(self, item):
        t = item.toks
        b = next(k for k, x in enumerate(t) if x.text == "{")
        e = match(t, b, item.file)
        out, k = [], b + 1
        stmt = []
        for x in t[b + 1:e]:
            stmt.append(x)
            if x.text in ("(", "{") and x.kind == "op" and not any(y.text == "=" for y in stmt):
                self.err(item.file, x.line, f"struct {item.name} used on the device has more than data members")
            if x.text == ";":
                # drop default initialisers
                parts = split_commas(stmt[:-1])
                clean = []
                for p in parts:
                    eq = next((q for q, y in enumerate(p) if y.text == "="), len(p))
                    clean.append(p[:eq])
                flat = clean[0]
                for p in clean[1:]:
                    flat = flat + [Tok("op", ",", p[0].line)] + p
                out.append(self.device(flat, item).rstrip() + ";")
                stmt = []
        return f"struct {item.name}\n{{" + "".join(out) + "\n};\n"

    def msl_other(self, item):
        if item.kind == "const":
            s = self.device(item.toks, item).strip()
            return re.sub(r"^const\b", "constant", s) + "\n"
        if item.kind == "macro":
            text = item.toks[0].text
            if item.name == "GSAMG_ROW":
                text = re.sub(r"\s*\\\n\s*", " ", text)
                if text.count(ROW_LOOP) != 1:
                    self.err(item.file, item.line, "the row loop of GSAMG_ROW changed upstream")
                row = "{ int j_ = 0; " + written_out(
                    "j_", "w_", lambda o, _: f"{{ const int k = b_ + 32*(j_ + {o}); body }}", UNROLL_ROW) + " }"
                # every kernel calls its columns col: 16 or 32 bits (gsmShortCols)
                for a, b in (("(i) >> 5", "gsm_p >> 5"), ("((i) & 31)", "(gsm_p & 31)")):
                    if text.count(a) != 1:
                        self.err(item.file, item.line, "the place of a row in GSAMG_ROW changed upstream")
                    text = text.replace(a, b)
                text = text.replace(ROW_LOOP, "if (gsmFormat & 1) { const gsmCols16 cols_(col, i, n); "
                                              f"{{ const gsmCols16 col = cols_; {row} }} }} else {row}")
            m = re.match(r"\s*#\s*define\s+\w+(\([^)]*\))?", text)
            body = lex(text[m.end():], item.file, item.line, pp=False)
            return m.group(0).strip() + self.device(body, item) + "\n"
        toks = [t for t in item.toks if t.text not in ("static",)]
        if item.kind == "helper":
            toks = self.local_pointers(self.pointer_params(self.unroll(toks, item), item))
        toks, _ = self.expand(toks, item)
        if item.shared:
            a = next(k for k, t in enumerate(toks) if t.text == "__shared__")
            while toks[a - 1].kind in BLANK:
                a -= 1
            b = a
            for _ in item.shared:
                b = next(k for k in range(b, len(toks)) if toks[k].text == ";") + 1
            toks = toks[:a] + toks[b:]
        if item.shared or item.ctx:
            # the thread indices and the arrays arrive as trailing parameters
            p = next(k for k, t in enumerate(toks) if t.text == "(")
            q = match(toks, p, item.file)
            extra = "".join(f", const uint3 {n}" for n in item.ctx)
            extra += "".join(f", threadgroup {ty}* {nm}" for ty, nm, _ in item.shared)
            toks = toks[:q] + [Tok("raw", extra, toks[q].line)] + toks[q:]
        return f'#line {item.line} "{item.file}"\n' + self.device(toks, item).strip() + "\n"

    def msl(self, items, only=None):
        """The device code of one file, with what it needs from others"""
        kernels = [x for x in items if x.kind == "kernel" and (only is None or x.name in only)]
        seen, order = {}, []
        for x in items:
            if x.kind == "kernel":
                if x.name in seen:
                    self.err(x.file, x.line, f"two kernels named {x.name} in one file")
                seen[x.name] = x
        file = items[0].file if items else ""
        done, listed = set(), set()

        def need(item):
            for t in item.toks:
                sub = [t] if t.kind != "pp" else lex(t.text, item.file, t.line, pp=False)
                for w in sub:
                    n = w.text
                    if w.kind != "id" or n in done or n in PRELUDE or n == item.name:
                        continue
                    d = self.find(n, file)
                    if d is None or d.kind in ("kernel", "host"):
                        continue
                    done.add(n)
                    if id(d) in listed:         # an enum, by another of its names
                        continue
                    listed.add(id(d))
                    need(d)
                    order.append(d)
        for k in kernels:
            need(k)
        for x in items:
            if x.kind == "helper" and x.name not in done and x.name not in PRELUDE and only is None:
                self.log(f"skipped: {x.file}:{x.line}: helper {x.name}, no kernel here uses it")
        text = [self.msl_struct(d) if d.kind == "struct" else self.msl_other(d) for d in order]
        for k in kernels:
            if k.template and not k.values:
                self.log(f"skipped: {k.file}:{k.line}: template kernel {k.name} is never launched")
        return self.prelude + "\n" + "".join(text) + "".join(self.msl_kernel(k) for k in kernels)

    # -------- host side

    def host_tokens(self, toks, file, where=None):
        out, i = [], 0
        while i < len(toks):
            t = toks[i]
            s = t.text
            if t.kind == "pp":
                m = re.match(r"\s*#\s*define\s+\w+(\([^)]*\))?", s)
                if m:
                    s = m.group(0) + self.host_tokens(
                        lex(s[m.end():], file, t.line, pp=False), file)
                elif self.api and re.match(rf'\s*#\s*include\s*"{re.escape(self.api)}"', s):
                    s = s.replace(self.api, "gsf_" + self.api)
            elif t.kind == "id":
                if s in CUDA_WORDS:
                    self.err(file, t.line, f"{s} in a place the translator does not know")
                s = "gsReal" if s == "double" else self.rename.get(s, s)
            elif is_float_literal(t):
                s = self.constant(t, file, where)
            elif t.kind == "op" and s == "<<<":
                self.err(file, t.line, "cannot read this kernel launch")
            if t.kind == "id" and s[0] == "k":
                # ns::kFoo<<<: the qualifier is already in out, one entry a token
                q = i
                while q >= 2 and toks[q - 1].text == "::" and toks[q - 2].kind == "id":
                    q -= 2
                j = self.launch_at(toks, i, file, text_of(toks[q:i]))
                if j:
                    del out[len(out) - (i - q):]
                    s, i = j
            out.append(s)
            i += 1
        return "".join(out)

    def launch_at(self, toks, i, file, qual=""):
        """If toks[i] starts kFoo<<<...>>>(...): (its GS_LAUNCH text, last index)"""
        a = step(toks, i)
        targs = []
        if a is not None and toks[a].text == "<" and toks[i].text[0] == "k":
            # kFoo<3><<<: the template arguments; kFoo<3 may also be a comparison
            k = a
            while k is not None and toks[k].text not in (">", ";", "{", "(", ">>>", "<<<"):
                k = step(toks, k)
            n = step(toks, k) if k is not None and toks[k].text == ">" else None
            if n is None or toks[n].text != "<<<":
                return None
            targs = [text_of(p).strip() for p in split_commas(toks[a + 1:k])]
            a = n
        if a is None or toks[a].text != "<<<":
            return None
        name, line = toks[i].text, toks[i].line
        b = step(toks, i, -1)
        if b is not None and toks[b].text in (".", "->"):
            self.err(file, line, f"launch of a member named {name}")
        e = a + 1
        while e < len(toks) and toks[e].text != ">>>":
            e = match(toks, e, file) + 1 if toks[e].kind == "op" and toks[e].text in PAIR else e + 1
        geo = [text_of(p).strip() for p in split_commas(toks[a + 1:e])]
        p = step(toks, e) if e < len(toks) else None
        if p is None or toks[p].text != "(" or len(geo) not in (2, 4) or (len(geo) == 4 and geo[2] != "0"):
            self.err(file, line, f"cannot read the launch of {name}")
        q = match(toks, p, file)
        kernel = self.find(name, file)
        if kernel is None or kernel.kind != "kernel":
            self.err(file, line, f"launch of unknown kernel {name}")
        if kernel.template:
            values = tuple({"true": "1", "false": "0"}.get(v, v) for v in targs)
            if not values or not all(re.fullmatch(r"\d+", v) for v in values):
                self.err(file, line, f"template arguments of {name} are not literals")
            if values not in kernel.values:
                self.err(file, line, f"{name}<{','.join(values)}> was not instantiated")
            name = f"{name}_{'_'.join(values)}"
        elif targs:
            self.err(file, line, f"{name} is not a template")
        args = self.host_tokens(toks[p + 1:q], file)
        host = lambda s: self.host_tokens(lex(s, file, line, pp=False), file)
        stream = host(geo[3]) if len(geo) == 4 else "0"
        lost = newlines(toks[i:p])
        return f"GS_LAUNCH({qual}{name}, {host(geo[0])}, {host(geo[1])}, {stream}, {args}){lost}", q

    def host_kernel(self, item, lib):
        ptoks, body = self.kernel_parts(item)
        ids_used = {t.text for t in body if t.kind == "id"}
        reduces = "true" if ids_used & PRELUDE_TG else "false"
        out = []
        for name, _ in self.names(item):
            m, ids = [], []
            for decl, _, default in self.params(ptoks, item):
                s = " ".join(self.host_tokens(self.member(decl), item.file, item.name).split())
                ids.append(re.search(r"(\w+)$", s).group(1))
                if default:
                    s += " = " + self.host_tokens(default, item.file, item.name).strip()
                m.append(s)
            # where the runtime finds the format of the matrix (gsmFormat)
            cols = f", offsetof({name}_Args, col)" if "GSAMG_ROW" in ids_used else ""
            # make() converts the arguments as the call of a function does
            out.append(
                f"struct {name}_Args {{ {' '.join(x + ';' for x in m)} "
                f"static {name}_Args make({', '.join(m)}) {{ {name}_Args gsmR = {{}}; "
                f"{' '.join(f'gsmR.{x} = {x};' for x in ids)} return gsmR; }} "
                f"static gsmKernel& kernel() "
                f'{{ static gsmKernel k = {{&::{lib}, "{name}", sizeof({name}_Args), nullptr, {reduces}{cols}}}; return k; }} }};')
        return " ".join(out) + newlines(item.toks)

    # -------- driver

    def parse(self, text, file):
        """Read one upstream file and note its declarations"""
        toks = resolve_conditionals(lex(text, file), self.defines, file)
        items = self.parsed[file] = split_items(toks, file)
        for x in items:
            if x.kind == "struct":
                self.types.add(x.name)
            if x.name:
                self.known.setdefault(x.name, []).append(x)
            if x.kind == "enum":
                w = [t for t in x.toks if t.kind not in BLANK]
                for k, t in enumerate(w):
                    if t.kind == "id" and w[k - 1].text in ("{", ","):
                        self.known.setdefault(t.text, []).append(x)
            if x.kind == "kernel":
                self.kernel_parts(x)
            if x.kind == "helper" and x.name not in PRELUDE:
                self.shared_arrays(x)
                used = {t.text for t in x.toks if t.kind == "id"}
                x.ctx = [n for n in ("blockIdx", "threadIdx", "blockDim") if n in used]
        src = text_of([t if t.kind != "comment" else Tok("ws", " ", 0) for t in toks])
        for m in re.finditer(r"\b(k\w+)\s*<([^<>;(){}]+)>\s*<<<", src):
            v = tuple({"true": "1", "false": "0"}.get(a.strip(), a.strip()) for a in m.group(2).split(","))
            if all(re.fullmatch(r"\d+", a) for a in v):
                self.launched.append((m.group(1), v, file))

    def shared_arrays(self, x):
        t = x.toks
        m = re.match(r"\s*template\s*<\s*int\s+(\w+)\s*>", text_of(t))
        x.tparam = m.group(1) if m else None
        for k, u in enumerate(t):
            if u.text != "__shared__":
                continue
            e = next(q for q in range(k, len(t)) if t[q].text == ";")
            sig = [w for w in t[k + 1:e] if w.kind not in BLANK]
            o = next((q for q, w in enumerate(sig) if w.text == "["), None)
            if o is None or o < 2 or sig[-1].text != "]" or any(w.text in (",", "[") for w in sig[o + 1:]):
                self.err(x.file, u.line, f"__shared__ in helper {x.name} is not one plain array: "
                                         "replace the helper in the prelude")
            ty = "gsReal" if sig[0].text == "double" else text_of(sig[:o - 1])
            x.shared.append((ty, sig[o - 1].text, text_of(sig[o + 1:-1])))

    def emit(self, file, only=None):
        """(host text, MSL text) of a parsed file"""
        lib = "gsmLib_" + re.sub(r"\W", "_", file)
        items = self.parsed[file]
        for name, v, f in self.launched:
            k = self.find(name, f)
            if k and k.kind == "kernel" and k.template and v not in k.values:
                k.values.append(v)
        by = {x.name: x for x in items if x.kind == "kernel"}
        if only is not None:
            missing = set(only) - set(by)
            if missing:
                raise Unsupported(f"{file}: no kernel named {', '.join(sorted(missing))}")
        msl = self.msl(items, only)
        host = []
        for x in items:
            if x.kind == "kernel":
                if only is None or x.name in only:
                    host.append(self.host_kernel(x, lib))
                    if only is not None:
                        host.append("\n")
            elif only is not None:
                continue
            elif x.kind == "helper":
                host.append(newlines(x.toks))
            else:
                where = next((t.text for t in x.toks[1:] if t.kind == "id"), None) \
                    if x.toks[0].text in ("class", "struct") else None
                host.append(self.host_tokens(x.toks, file, where))
        once = "" if file.endswith(".cu") else "#pragma once\n"
        head = f'// Generated by cu2metal.py from {file}: do not edit\n{once}#include "gsMetal.h"\nextern gsmLibrary {lib};\n'
        if only is None:
            head += f'#line 1 "{file}"\n'
        # gsReal against a double literal: std::max(x, 0.0) no longer deduces one type
        body = re.sub(r"\bstd::(max|min)\s*\(", lambda m: f"gsm{m.group(1).capitalize()}(", "".join(host))
        if only is None and file == "gsAmg.cuh":
            body = self.hook_amg_dd(body, file)
        elif only is None and file == "gsBlockAmg.cuh":
            body = self.hook_bamg_dd(body, file)
        elif only is None and file == "gpuSimple.cu":
            body = self.hook_phase_sync(body, file)
        return head + body, msl

    def hook_phase_sync(self, body, file):
        """gsIterate's sync() calls serve only the phase times it reports (upstream's
        transient steps go without them, see gsSolverImpl::check): wait for the GPU
        there only when gsmPhaseTiming() asks for exact times. No other function's
        sync() is touched."""
        m = re.search(r"^int\s+(?:gsf_)?gsIterate\s*\([^)]*\)\s*\{.*?^\}", body, re.S | re.M)
        fn, n = re.subn(r"\bs\.sync\(\);", "(gsmPhaseTiming() ? s.sync() : s.check());",
                        m.group(0)) if m else ("", 0)
        if not n:
            self.err(file, 1, "gsIterate phase timing hook pattern changed")
        return body[:m.start()] + fn + body[m.end():]

    def hook_amg_dd(self, body, file):
        body, n1 = re.subn(
            r"(cudaGraphExec_t\s+graph_\s*=\s*nullptr;)",
            r"\1 gsmAmgDD* dd_ = nullptr;",
            body, count=1)
        body, n2 = re.subn(
            r"(if\s*\(graph_\)\s*\{\s*cudaGraphExecDestroy\(graph_\);\s*graph_\s*=\s*nullptr;\s*\})",
            r"gsmAmgFreeDD(dd_); \1",
            body, count=1)
        # start(), again() and solve()'s last three: see gsMetal.h, used by tools/kernels.patch
        hook = (
            "void start(const gsReal* b, const gsReal* x) { if (!gsmUseFloatKrylov()) gsmAmgStartDD("
            "dd_, lv_[0].n, lv_[0].ss, lv_[0].sc, lv_[0].vds, lv_[0].b, b, x, opt_.batch); } "
            "bool again(const Result& r, const gsReal tolL1) const { "
            "return gsmUseFloatKrylov() ? r.converged : gsmAmgAgainDD(dd_, tolL1); } "
            "Result solve(const gsReal* b, gsReal* x, const gsReal tolL1, const int maxIter, "
            "const bool started = false, float* rate = nullptr, const std::function<void()>& after = nullptr) { "
            "if (gsmUseFloatKrylov()) { const Result r = solveFloat(b, x, tolL1, maxIter); if (after) after(); return r; } "
            "const gsmKrylovResult kr = gsmAmgSolveDD("
            "dd_, lv_[0].n, lv_[0].ss, lv_[0].sc, lv_[0].vds, lv_[0].b, &lv_[0].x, "
            "b, x, tolL1, maxIter, opt_.batch, "
            "[](void* p) { static_cast<Solver*>(p)->vcycle(0); }, this, started, rate, after); "
            "return Result{kr.iters, gsReal(kr.r0), gsReal(kr.r), kr.converged, kr.finite}; } "
            "Result solveFloat(const gsReal* b, gsReal* x, const gsReal tolL1, const int maxIter) {"
        )
        body, n3 = re.subn(
            r"Result\s+solve\(const\s+gsReal\*\s+b,\s*gsReal\*\s+x,\s*const\s+gsReal\s+tolL1,\s*const\s+int\s+maxIter\)\s*\{",
            lambda m: hook,
            body, count=1)
        if (n1, n2, n3) != (1, 1, 1):
            self.err(file, 1, f"gsAmg mixed-precision hook pattern changed ({n1},{n2},{n3})")
        # 16-bit columns once a level's structure is complete
        body, n = re.subn(r"GS_LAUNCH\(kSellFill,[^;]*L\.ss, L\.sc, L\.sm\);", r"\g<0> L.sc = gsmShortCols(L.sc, L.ss, L.sm, L.rowPtr, L.n);", body)
        if n != 1:
            self.err(file, 1, "gsAmg column hook pattern changed")
        return body

    def hook_bamg_dd(self, body, file):
        body, n1 = re.subn(
            r"(cudaGraphExec_t\s+cycle_\s*=\s*nullptr;)",
            r"\1 gsmBamgDD* dd_ = nullptr;",
            body, count=1)
        body, n2 = re.subn(
            r"(if\s*\(cycle_\)\s*\{\s*cudaGraphExecDestroy\(cycle_\);\s*cycle_\s*=\s*nullptr;\s*\})",
            r"gsmBamgFreeDD(dd_); \1",
            body, count=1)
        hook = (
            "if (!gsmUseFloatKrylov()) { const gsmKrylovResult kr = gsmBamgSolveGcrDD("
            "dd_, lv_[0].n, lv_[0].rowPtr, lv_[0].col, lv_[0].vd, lv_[0].b, &lv_[0].x, "
            "b, x, double(relTol), maxIter, opt_.restart, opt_.stallRestarts, double(opt_.stallFactor), "
            "[](void* p) { static_cast<Solver*>(p)->vcycle(0); }, this); "
            "return Result{kr.iters, gsReal(kr.r0), gsReal(kr.r), kr.converged, kr.finite}; } "
        )
        body, n3 = re.subn(
            r"(Result\s+solveGcr\(const\s+gsReal\*\s+b,\s*gsReal\*\s+x,\s*const\s+gsReal\s+relTol,\s*const\s+int\s+maxIter\)\s*\{)",
            lambda m: m.group(1) + " " + hook,
            body, count=1)
        if (n1, n2, n3) != (1, 1, 1):
            self.err(file, 1, f"gsBlockAmg mixed-precision hook pattern changed ({n1},{n2},{n3})")
        return body

    def translate(self, text, file, only=None):
        self.parse(text, file)
        return self.emit(file, only)


def embed(msl, file):
    lib = "gsmLib_" + re.sub(r"\W", "_", file)
    if ')GSM"' in msl:
        raise Unsupported(f"{file}: the MSL contains the raw string's end mark")
    return (f'// Generated by cu2metal.py from {file}: do not edit\n#include "gsMetal.h"\n'
            f'extern gsmLibrary {lib};\ngsmLibrary {lib} = {{"{file}", R"GSM({msl})GSM", nullptr}};\n')


def api_names(text, file):
    """gpuSimple.h's functions, struct tags and typedefs -> their gsf_ names"""
    toks = [t for t in lex(text, file) if t.kind not in BLANK and t.kind != "pp"]
    names = set()
    for i, t in enumerate(toks):
        if t.text == "GS_API":
            p = next(k for k in range(i, len(toks)) if toks[k].text == "(")
            names.add(toks[p - 1].text)
        elif t.text == "struct" and toks[i + 1].kind == "id":
            names.add(toks[i + 1].text)
        elif t.text == "typedef":
            k, depth = i, 0
            while toks[k].text != ";" or depth:
                depth += (toks[k].text == "{") - (toks[k].text == "}")
                k += 1
            names.add(toks[k - 1].text)
    return {n: "gsf_" + n for n in names}


def api_header(toks):
    """The tokens of gpuSimple.h for its single-precision twin, which is read
    after the original in one file: without the enums and inline functions
    (the original's serve), and with its own include guard"""
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t.text in ("enum", "static"):
            end = ";" if t.text == "enum" else "}"
            depth = 0
            while toks[i].text != end or depth > (end == "}"):
                depth += (toks[i].text == "{") - (toks[i].text == "}")
                i += 1
        elif t.kind == "pp" and re.match(r"\s*#\s*(ifndef|define)\s+\w+_H\s*$", t.text):
            out.append(Tok("pp", re.sub(r"(\w+_H)", r"gsf_\1", t.text), t.line))
        else:
            out.append(t)
        i += 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--define", action="append", default=[],
                    help="NAME=VALUE, or NAME= for a name that is known to be undefined")
    ap.add_argument("--api", help="gpuSimple.h: rename its symbols to gsf_*")
    ap.add_argument("--only", help="translate just these kernels (comma-separated)")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    # conditional graph nodes do not exist here
    defines = {"GS_NO_COND_GRAPH": "1", "CUDART_VERSION": "12000", "_WIN32": None, "GS_BUILD_DLL": None, "__cplusplus": "201402"}
    for d in a.define:
        n, _, v = d.partition("=")
        defines[n] = v or (None if "=" in d else "1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prelude = (Path(__file__).resolve().parent.parent/"prelude"/"gsPrelude.metal").read_text()
    try:
        rename = {}
        if a.api:
            h = Path(a.api)
            rename = api_names(h.read_text(), h.name)
            tr = Translator(prelude, defines, rename)
            (out/("gsf_" + h.name)).write_text(
                f'#include "gsMetal.h"\n#include "{h.name}"\n'
                + tr.host_tokens(api_header(lex(h.read_text(), h.name)), h.name))
        tr = Translator(prelude, defines, rename)
        tr.api = Path(a.api).name if a.api else None
        if a.api:
            # device code uses its enums and structs
            tr.parse(Path(a.api).read_text(), tr.api)
        for f in map(Path, a.files):
            tr.parse(f.read_text(), f.name)
        for f in map(Path, a.files):
            host, msl = tr.emit(f.name, a.only.split(",") if a.only else None)
            (out/f.name).write_text(host)
            (out/(f.name + ".msl")).write_text(msl)
            (out/(f.name + ".msl.cpp")).write_text(embed(msl, f.name))
    except Unsupported as e:
        sys.exit(f"cu2metal: error: {e}")


if __name__ == "__main__":
    main()
