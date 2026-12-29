#pragma once

#include <deque>

#include "hamiltonian_cut.h"

namespace librpa_int::qsgw
{
using HartreeGrid = std::map<int, Matz>;

// A new history belongs to each fixed-XC problem. Extrapolate the spatial AO
// operator on the SCF mesh only. Band samples carry no density or DIIS weight.
class HartreeMixer
{
    struct Sample
    {
        HartreeGrid residual, damped;
    };
    std::deque<Sample> samples_;
    std::deque<std::deque<double>> gram_;
    std::vector<double> weights() const;

public:
    HartreeGrid advance(const HartreeGrid& trial, const HartreeGrid& output);
};

double hartree_error(const HartreeGrid& trial, const HartreeGrid& output);
SpinKMatrixMap project_hartree(const HartreeGrid& ao, const MeanField& reference);
SpinKMatrixMap replace_hartree(const SpinKMatrixMap& initial, const SpinKMatrixMap& entering,
                               const SpinKMatrixMap& trial, const SpinKMatrixMap& reference,
                               const MeanField& frozen, const HamiltonianCutOptions& cut);
}  // namespace librpa_int::qsgw
