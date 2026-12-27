// fastFieldValue.C: OpenFOAM's volFieldValue function object without its
// temporary fields and with a faster search. It takes the place of OpenFOAM's
// under the same type name, so cases need no change.
//
// OpenFOAM's copies every field three times and compares one cell at a time.
// The four that Eddy3D writes into a case took 87 ms per iteration at 1.05M
// cells, more than the iteration itself takes on the GPU.
//
// What it writes is the same, digit for digit: the searches find the first of
// equal extremes, and the sums add the cells one by one in their order.
// Everything else (other operations, zones, weights, field types, parallel
// runs) is left to OpenFOAM's.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#include "volFieldValue.H"
#include "volFields.H"
#include "firstBest.H"

#include <functional>

#pragma STDC FP_CONTRACT OFF    // a product is rounded before it is added

namespace
{

using namespace Foam;

class fastFieldValue
:
    public functionObjects::fieldValues::volFieldValue
{
    template<class Value>
    label search(const label n, const Value value) const
    {
        return
            operation_ == operationType::min || operation_ == operationType::minMag
          ? firstBest(n, value, std::less<scalar>())
          : firstBest(n, value, std::greater<scalar>());
    }

    //- As volFieldValue::writeValues
    template<class Type>
    void writeResult(const word& name, const Type& value, const label celli = -1)
    {
        resultDict_.add(name, value, true);
        file() << tab << value;
        Log << "    " << operationTypeNames_[operation_] << "(" << zone_.name()
            << ") of " << name << " = " << value;
        if (celli != -1)
        {
            const point& cc = fieldValue::mesh_.C()[celli];
            Log << " at location " << cc << " in cell " << celli;
            if (writeLocation_) file() << tab << cc << tab << celli;
        }
        Log << endl;
    }

    //- The operation, if it is an average
    template<class Type>
    bool average(const word& name, const Field<Type>& values)
    {
        const bool byVolume = operation_ == operationType::volAverage;
        if (!byVolume && operation_ != operationType::average) return false;

        const scalarField& V = fieldValue::mesh_.V();
        Type sum = Zero;
        scalar sumWeights = 0;
        forAll(values, i)
        {
            const scalar w = byVolume ? V[i] : 1;
            const Type wv(w*values[i]);
            sum += wv;
            sumWeights += w;
        }
        writeResult(name, Type(sum/max(sumWeights, vSmall)));
        return true;
    }

    void writeField(const word& name, const scalarField& values)
    {
        if (average(name, values)) return;
        const scalar* const v = values.begin();
        const bool ofMag = operation_ == operationType::minMag || operation_ == operationType::maxMag;
        auto value = [=](const label i) { return ofMag ? mag(v[i]) : v[i]; };
        const label i = search(values.size(), value);
        writeResult(name, value(i), i);
    }

    void writeField(const word& name, const vectorField& values)
    {
        if (average(name, values)) return;
        const vector* const v = values.begin();
        auto value = [=](const label i) { return mag(v[i]); };
        const label i = search(values.size(), value);
        writeResult(name, value(i), i);
    }

    bool canWrite() const
    {
        const bool ofMag = operation_ == operationType::minMag || operation_ == operationType::maxMag;
        const bool ofValue = operation_ == operationType::min || operation_ == operationType::max;
        const bool average = operation_ == operationType::average || operation_ == operationType::volAverage;
        if
        (
            !(ofMag || ofValue || average) || !fields_.size()
         || !zone_.all() || !zone_.nCells() || Pstream::parRun()
         || writeFields_ || writeNCells_ || writeVolume_
         || weightFieldNames_.size() || scaleFactor_ != 1
        )
        {
            return false;
        }
        forAll(fields_, i)
        {
            if
            (
                !obr_.foundObject<volScalarField>(fields_[i])
             && (ofValue || !obr_.foundObject<volVectorField>(fields_[i]))
            )
            {
                return false;
            }
        }
        return true;
    }

public:

    using volFieldValue::volFieldValue;

    //- As volFieldValue::write
    virtual bool write()
    {
        if (!canWrite()) return volFieldValue::write();

        fieldValue::write();
        writeTime(file());
        forAll(fields_, i)
        {
            const word& name = fields_[i];
            if (obr_.foundObject<volScalarField>(name))
            {
                writeField(name, obr_.lookupObject<volScalarField>(name).primitiveField());
            }
            else
            {
                writeField(name, obr_.lookupObject<volVectorField>(name).primitiveField());
            }
        }
        file() << endl;
        Log << endl;

        return true;
    }
};


//- OpenFOAM's is in the table already: its library is linked, so it is
//  initialised before this file
const bool replaced = functionObject::dictionaryConstructorTablePtr_->set
(
    functionObjects::fieldValues::volFieldValue::typeName,
    functionObject::adddictionaryConstructorToTable<fastFieldValue>::New
);

} // namespace
