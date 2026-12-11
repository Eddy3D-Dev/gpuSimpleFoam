#!/usr/bin/env python3
"""eddy3d-native.py <study folder>: the chains an Eddy3D wind study's own container scripts run
(E3D build-case --write-scripts, engine docker), as native bash for a machine with OpenFOAM sourced.
Writes mesh.sh (Scripts/01_Mesh.sh) and prep.sh (Scripts/03_Simulate_<case>.sh up to the solver)
into the study folder; both expect STUDY=<study folder>. The solver command is left to the caller."""
import glob, os, re, sys

study = sys.argv[1].rstrip('/')


def payload(script):   # the bash the container is handed after -c '...'
    line = next(l for l in open(script) if l.lstrip().startswith("-c '"))
    p = line.strip()[4:-1].replace("'\"'\"'", "'")
    p = p.replace('export PATH=/usr/bin:$PATH && ', '').replace('source /opt/openfoam14/etc/bashrc && ', '')
    p = re.sub(r' && echo "[^"]*DONE[^"]*" && sleep 5$', '', p)
    assert 'openfoam14' not in p and 'sleep' not in p, p[-200:]
    return p.replace('cd /case/', 'cd "$STUDY"/')


def write(name, chain):
    with open(os.path.join(study, name), 'w') as f:
        f.write('#!/bin/bash\n' + chain + '\n')


write('mesh.sh', payload(os.path.join(study, 'Scripts', '01_Mesh.sh')))
sims = sorted(glob.glob(os.path.join(study, 'Scripts', '03_Simulate_case_*.sh')))
assert len(sims) == 1, 'one direction case expected'
sim = payload(sims[0])
m = re.search(r' && (gpuSimpleFoam|foamRun)\b.*?\| tee -a run_01_foamRun.txt', sim)
assert m, 'no solver command in ' + sims[0]
write('prep.sh', sim[:m.start()])
print('mesh.sh, prep.sh written; the study launches:', m.group(0)[4:])
