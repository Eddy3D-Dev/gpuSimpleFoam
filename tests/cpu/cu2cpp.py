#!/usr/bin/env python3
"""cu2cpp.py SOURCE_DIR OUT_DIR: rewrite CUDA kernel launches as C++ calls.

    name<<<grid, block[, 0, stream]>>>(args);  ->  cushim::launch(grid, block, [&]{ name(args); });

Only the clock register is rewritten besides; include/cuda_runtime.h supplies the rest of the language.
This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
"""
import pathlib
import re
import sys


def closing(text, i, a, b):
    depth = 0
    for j in range(i, len(text)):
        if text[j] == a:
            depth += 1
        elif text[j] == b:
            depth -= 1
            if depth == 0:
                return j
    raise SystemExit("unbalanced " + a)


def split(args):
    out, depth, last = [], 0, 0
    for i, c in enumerate(args):
        depth += (c in "([{") - (c in ")]}")
        if c == "," and depth == 0:
            out.append(args[last:i])
            last = i + 1
    return [a.strip() for a in out + [args[last:]]]


def convert(text):
    out, at, count = [], 0, 0
    while True:
        i = text.find("<<<", at)
        if i < 0:
            out.append(text[at:])
            return "".join(out), count
        # the kernel's name, with template arguments if it has any
        name = re.search(r"[A-Za-z_][\w:]*(\s*<[^<>;{}]*>)?\s*$", text[at:i])
        if not name:
            raise SystemExit("no kernel name before <<< : " + text[i - 60:i + 20])
        j = text.index(">>>", i)
        grid, block = split(text[i + 3:j])[:2]
        k = text.index("(", j)
        e = closing(text, k, "(", ")")
        out += [text[at:at + name.start()], f"cushim::launch({grid}, {block}, [](auto... a){{ {name.group(0).strip()}(a...); }}, {text[k + 1:e]})"]
        at, count = e + 1, count + 1


src, dst = map(pathlib.Path, sys.argv[1:3])
dst.mkdir(parents=True, exist_ok=True)
total = 0
for f in sorted([*src.glob("*.cu"), *src.glob("*.cuh"), *src.glob("*.h")]):
    # the only inline PTX is the clock of the spinning kernel, which must not spin here
    text = re.sub(r'asm volatile\("mov\.u64 %0, %%globaltimer;" : "=l"\((\w+)\)\)', r'\1 = cushim::globaltimer()', f.read_text())
    text, n = convert(text)
    (dst / (f.stem + ".cpp" if f.suffix == ".cu" else f.name)).write_text(text)
    total += n
print(f"{total} kernel launches")
