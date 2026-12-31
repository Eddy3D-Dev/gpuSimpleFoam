#!/usr/bin/env python3
"""compare.py: compare the fields of two OpenFOAM case directories.

For each field written in both cases at the time compared (by default the
latest time both have), volume and surface (phi), the internal values are
read from the ASCII files and the largest absolute difference is reported against the range of
the first case's values (max - min over every cell and component):

    field  cells  max|diff|  range  max|diff|/range

    python3 compare.py caseA caseB [--time T] [--fields U p k] [--tol 1e-9]
    python3 compare.py caseA caseB --exact

--exact asks for the values to be equal bit for bit (as written: run both
cases with writePrecision 17 or more, or a difference below the written
digits goes unseen). --tol fails (exit status 1) when any field's
max|diff|/range is above it. Only the Python standard library is used.
"""

import argparse
import math
import re
import sys
from pathlib import Path

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)", re.I)
SKIP = {"uniform", "nonuniform"}


def is_time(name):
    try:
        float(name)
    except ValueError:
        return False
    return True


def times(case):
    return {p.name: float(p.name) for p in Path(case).iterdir() if p.is_dir() and is_time(p.name)}


def read_internal(path):
    """The internal field of a volume field file as a flat list of floats,
    and the number of components per cell (1 or 3, 6, 9)."""
    text = Path(path).read_text(errors="replace")
    if "binary" in text[:2000] and re.search(r"format\s+binary", text[:2000]):
        raise ValueError(f"{path}: binary format (write the cases in ascii)")
    i = text.find("internalField")
    if i < 0:
        raise ValueError(f"{path}: no internalField")
    rest = text[i + len("internalField"):]
    m = re.match(r"\s*(uniform|nonuniform)\s*", rest)
    if not m:
        raise ValueError(f"{path}: cannot read internalField")
    rest = rest[m.end():]
    if m.group(1) == "uniform":
        end = rest.index(";")
        vals = [float(x) for x in NUMBER.findall(rest[:end])]
        return vals, len(vals), True
    # nonuniform List<type> N ( ... ) ;
    m = re.match(r"List<(\w+)>\s*(\d+)\s*\(", rest)
    if not m:
        raise ValueError(f"{path}: cannot read the nonuniform list")
    kind, n = m.group(1), int(m.group(2))
    body_start = m.end()
    end = re.compile(r"\)\s*;").search(rest, body_start)
    # the list's own closing parenthesis is the last ')' before the ';'
    close = rest.rfind(")", body_start, end.end())
    vals = [float(x) for x in NUMBER.findall(rest[body_start:close])]
    ncmpt = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9, "sphericalTensor": 1}.get(kind)
    if ncmpt is None:
        raise ValueError(f"{path}: list of {kind}")
    if len(vals) != n*ncmpt:
        raise ValueError(f"{path}: {len(vals)} values for {n} {kind}s")
    return vals, n, False


def field_names(tdir):
    out = []
    for p in sorted(Path(tdir).iterdir()):
        if not p.is_file() or p.suffix or p.name.endswith("_0"):
            continue
        head = p.read_text(errors="replace")[:1500]
        if re.search(r"class\s+(vol|surface)\w+Field", head):
            out.append(p.name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--time", help="time directory (default: latest in both)")
    ap.add_argument("--time-b", help="time directory of the second case (default: --time)")
    ap.add_argument("--fields", nargs="*", help="fields (default: every volume field in both)")
    ap.add_argument("--tol", type=float, help="fail when max|diff|/range is above this")
    ap.add_argument("--exact", action="store_true", help="fail unless every value is equal")
    ap.add_argument("--worst", type=int, default=0, metavar="N", help="also print the rms and the N worst cells of each field")
    args = ap.parse_args()

    ta, tb = times(args.a), times(args.b)
    if args.time:
        t_a = args.time
        t_b = args.time_b or args.time
    else:
        common = set(ta) & set(tb)
        common.discard("0")
        if not common:
            sys.exit("no common time directory (other than 0)")
        t_a = t_b = max(common, key=lambda k: ta[k])
    da, db = Path(args.a)/t_a, Path(args.b)/t_b
    names = args.fields or [f for f in field_names(da) if (db/f).is_file()]
    if not names:
        sys.exit(f"no fields in common in {da} and {db}")

    print(f"# {da}  vs  {db}")
    print(f"{'field':<10} {'cells':>9} {'max|diff|':>12} {'range':>12} {'diff/range':>11}  identical")
    bad = False
    for f in names:
        va, na, ua = read_internal(da/f)
        vb, nb, ub = read_internal(db/f)
        if ua and not ub:
            va = va*nb
            na = nb
        if ub and not ua:
            vb = vb*na
        if len(va) != len(vb):
            print(f"{f:<10} size differs: {len(va)} vs {len(vb)}")
            bad = True
            continue
        finite = all(math.isfinite(x) for x in va) and all(math.isfinite(x) for x in vb)
        dmax = max((abs(x - y) for x, y in zip(va, vb)), default=0.0)
        rng = (max(va) - min(va)) if va else 0.0
        rel = dmax/rng if rng > 0 else (0.0 if dmax == 0 else math.inf)
        same = va == vb
        print(f"{f:<10} {na:>9} {dmax:>12.4e} {rng:>12.4e} {rel:>11.3e}  {'yes' if same else 'no'}"
              + ("" if finite else "  NON-FINITE"))
        if args.worst and va and rng > 0:
            nc = len(va)//na
            diff = [max(abs(va[i + k] - vb[i + k]) for k in range(nc)) for i in range(0, len(va), nc)]
            rms = math.sqrt(sum(d*d for d in diff)/na)/rng
            top = sorted(range(na), key=diff.__getitem__, reverse=True)[:args.worst]
            print(f"           rms/range {rms:.2e}, above 1e-3: {sum(d > 1e-3*rng for d in diff)}, worst "
                  + ", ".join(f"{i}: {diff[i]/rng:.1e} ({'/'.join(f'{v:.6g}' for v in va[i*nc:i*nc + nc])}"
                              f" vs {'/'.join(f'{v:.6g}' for v in vb[i*nc:i*nc + nc])})" for i in top))
        if not finite or (args.exact and not same) or (args.tol is not None and rel > args.tol):
            bad = True
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
