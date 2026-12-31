"""Lengths of the double arrays that cross upstream's gpuSimple.h, as C++
expressions of the struct they belong to (i). genAdapter.py fails on a pointer
member that has no entry here: that is how an upstream API change is noticed."""

nC, nF, nB = "i.nCells", "i.nInternalFaces", "i.nBoundaryFaces"

LENGTHS = {
    "gsMesh.weights": nF, "gsMesh.Sf": f"3*{nF}", "gsMesh.magSf": nF,
    "gsMesh.nonOrthDeltaCoeffs": nF, "gsMesh.nonOrthCorrectionVectors": f"3*{nF}",
    "gsMesh.dOwner": f"3*{nF}", "gsMesh.dNeighbour": f"3*{nF}", "gsMesh.dCell": f"3*{nF}",
    "gsMesh.V": nC,
    "gsMesh.bSf": f"3*{nB}", "gsMesh.bMagSf": nB, "gsMesh.bDeltaCoeffs": nB,
    "gsMesh.bD": f"3*{nB}", "gsMesh.bURef": f"3*{nB}",
    "gsMesh.porD": f"9*{nC}", "gsMesh.porF": f"9*{nC}",
    "gsMesh.bKRef": nB, "gsMesh.bEpsRef": nB, "gsMesh.bY": nB, "gsMesh.bZ0": nB,
    "gsMesh.bCs": nB, "gsMesh.yCell": nC, "gsMesh.yBound": nB,
}

#: the structs the hand-written wrappers convert
STRUCTS = ["gsMesh", "gsControls", "gsReport", "gsCoupledControls", "gsCoupledReport",
           "gsFluidControls", "gsFluidReport"]  # what gsAdapter.cpp converts
