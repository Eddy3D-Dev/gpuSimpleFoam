#!/usr/bin/env python3
"""probe_stats.py <lo> <case>...: what a probes function object recorded of U in each run.
Per probe and run: mean, spread and range of the first component from iteration <lo> on, and its mean
over each sixth of the run. A cell that sits in one state for long shows in the sixths; a mean hides it."""
import glob, os, re, statistics, sys

lo = float(sys.argv[1])
runs = {}
for case in sys.argv[2:]:
    f = glob.glob(f'{case}/postProcessing/*/*/U')
    if not f:
        print(f'{os.path.basename(case)}: no probes'); continue
    lines = open(f[0]).read().splitlines()
    where = [m.group(1) for l in lines for m in [re.match(r'# Probe \d+ (\(.*\))', l)] if m]
    rows = [(float(l.split()[0]), [float(v.split()[0]) for v in re.findall(r'\(([^()]+)\)', l)])
            for l in lines if l.strip() and not l.startswith('#')]
    runs[os.path.basename(case)] = (where, rows)
for i in range(max((len(w) for w, _ in runs.values()), default=0)):
    print(f'probe {i} at {next(w[i] for w, _ in runs.values() if i < len(w))}, Ux')
    for name, (where, rows) in runs.items():
        v = [r[i] for t, r in rows if t >= lo and i < len(r)]
        if len(v) < 2:
            print(f'  {name:9s} no values'); continue
        allv = [r[i] for _, r in rows]; n = max(1, len(allv) // 6)
        sixths = ' '.join(f'{statistics.fmean(allv[k * n:(k + 1) * n]):6.2f}' for k in range(6) if allv[k * n:(k + 1) * n])
        print(f'  {name:9s} mean {statistics.fmean(v):6.2f}  sd {statistics.pstdev(v):5.2f}  min {min(v):6.2f}  max {max(v):6.2f}  sixths {sixths}')
