// firstBest.H: the search of fastFieldValue.C, tested by tests/runtimeTest.cpp
#ifndef firstBest_H
#define firstBest_H

// The first of the cells 0..n-1 whose value no other one beats, as OpenFOAM's
// loop finds it: a NaN in cell 0 stays the result, one elsewhere is passed over.
//
// Eight searches side by side, since a single one has to wait for each
// comparison before the next. Block by block, since memory is slow while the
// GPU works: only the block with the best value is read again for its cell.
//
// op has to return bool; the scalar that OpenFOAM's lessOp returns costs twice
// the time.
template<class Value, class Op>
int firstBest(const int n, const Value value, const Op op)
{
    const int lanes = 8, size = 1024;
    double best = value(0);
    int block = 0;
    for (int start = 0; start < n; start += size)
    {
        const int end = n - start < size ? n : start + size;
        double lane[lanes];
        for (int k = 0; k < lanes; k++) lane[k] = best;
        int i = start;
        for (; i + lanes <= end; i += lanes)
        {
            for (int k = 0; k < lanes; k++)
            {
                const double v = value(i + k);
                lane[k] = op(v, lane[k]) ? v : lane[k];
            }
        }
        for (; i < end; i++)
        {
            if (op(value(i), lane[0])) lane[0] = value(i);
        }
        for (int k = 1; k < lanes; k++)
        {
            if (op(lane[k], lane[0])) lane[0] = lane[k];
        }
        if (op(lane[0], best))
        {
            best = lane[0];
            block = start;
        }
    }

    for (int i = block; i < n; i++)
    {
        if (value(i) == best) return i;
    }
    return 0;   // NaN
}

#endif
