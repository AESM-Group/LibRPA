#pragma once

#include "gw_reproducibility.h"
#include "../mpi/base_mpi.h"
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <RI/ri/RI_Tools.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace librpa_int::gw_repro
{
// With replicated wavefunctions, independent time nodes share only Cs.
// For small cells a whole time node per rank avoids repeating the same
// intermediate products on every rank that needs a different output pair.
class TimeSlices
{
  public:
    template<class Basis>
    TimeSlices(const MpiCommHandler &world, bool eligible, int natoms, std::size_t aos,
               const Basis &auxiliary, std::size_t cells, std::size_t nodes,
               bool use_symmetry)
        : world_(world), nodes_(static_cast<int>(nodes))
    {
#if defined(LIBRI_HAS_OUTPUT_ATOM_OWNERS) && defined(LIBRPA_LIBRI_HAS_FINE_GRAINED_LOCK)
        // Conservative upper bound on a local dense real coefficient set.
        constexpr std::size_t elements = 64u * 1024u * 1024u / sizeof(double);
        if (!active() || !eligible || world.nprocs < 2 || !nodes || !small_basis(aos) ||
            !cells || !auxiliary.nb_total || auxiliary.nb_total > 1024)
            return;
        // Cs(I,J) has only the auxiliary functions of atom I. For a
        // single cell, sum_ij ni*nj*Ni <= max(Ni) * (sum_i ni)^2.
        auto aux = auxiliary.nb_total;
        if (cells == 1 && auxiliary.n_atoms == natoms)
        {
            aux = 0;
            for (int i = 0; i < natoms; ++i) aux = std::max(aux, auxiliary[i]);
        }
        if (!aux || cells > elements / aos / aos / aux) return;
        // Factor ranks over time first, then over left atoms. This keeps
        // contractions of the left coefficient reusable across right atoms.
        // A nearly full last batch costs less than splitting a single pair.
        const int ranks = world.nprocs;
        const auto slots = ((nodes + ranks - 1) / ranks) * ranks;
        const bool split_pairs = ranks > natoms * natoms;
        if (nodes * 8 >= slots * 7 || ((split_pairs || use_symmetry) && nodes * 4 >= slots * 3))
            width_ = ranks;
        else if (nodes_ >= ranks)
        {
            width_ = ranks;
            tail_ = nodes_ - nodes_ % ranks;
        }
        else
        {
            // If more ranks than nodes are available, give each node
            // the largest evenly sized team that can own whole pairs.
            int team = std::min(ranks / nodes_, natoms * natoms);
            while (team > 1 && ranks % team != 0) --team;
            width_ = ranks / team;
        }
        group_size_ = ranks / width_;
        if (group_size_ > 1)
            MPI_Comm_split(world.comm, local(), group_rank(), &group_);
        for (int i = 0; i < natoms; ++i)
        {
            atoms_.insert(i);
            if (i % ranks == world.myid) left_.insert(i);
            if (i % group_size_ == group_rank()) group_rows_.insert(i);
        }
#endif
    }
    ~TimeSlices()
    {
        if (group_ != MPI_COMM_NULL) MPI_Comm_free(&group_);
    }
    TimeSlices(const TimeSlices &) = delete;
    TimeSlices &operator=(const TimeSlices &) = delete;
    // After the full batches, a short remainder would leave many ranks
    // idle. Split its output pairs across the world, keeping the existing
    // full Cs. This transition is only used from one-rank groups.
    bool begin_tail(int first)
    {
        if (first != tail_) return false;
        width_ = 1;
        return true;
    }
    // In a short final batch a spare group can compute the other sign
    // using the same W(tau). Each sign retains its original term order.
    void share_signs(int first, const std::vector<double> &times)
    {
        const int remaining = count(first);
        // All ranks must execute the same number of barriers. In particular,
        // +0 and -0 compare equal and cannot identify separate sign owners.
        const bool paired = width_ >= 2 * remaining &&
            std::all_of(times.begin() + first, times.begin() + first + remaining,
                        [](double tau) { return tau > 0; });
        signs_ = paired ? remaining : 0;
        if (signs_) tail_ = -1;
    }
    bool one_sign() const { return signs_ > 0; }
    bool negative() const { return one_sign() && world_.myid / group_size_ >= signs_; }
    bool enabled() const { return width_ > 1; }
    int width() const { return width_; }
    int group_rank() const { return world_.myid % group_size_; }
    int group_size() const { return group_size_; }
    int local() const
    {
        if (!enabled()) return 0;
        const int slot = world_.myid / group_size_;
        return negative() ? slot - signs_ : slot;
    }
    int count(int first) const { return std::min(width_, nodes_ - first); }
    bool owns(int first) const { return local() < count(first); }
    // Idle ranks in the last batch still enter the existing world barriers.
    int local_node(int first) const { return first + (owns(first) ? local() : 0); }
    MPI_Comm contraction_comm() const
    {
        if (!enabled()) return world_.comm;
        return group_size_ == 1 ? MPI_COMM_SELF : group_;
    }

    template<class Solver, class Blocks>
    void set_cs(Solver &solver, const Blocks &blocks, const std::array<int, 3> &period,
                double threshold) const
    {
        if (!enabled()) return solver.set_Cs(blocks, threshold);
        // Preserve LibRI's order: period folding, communication, threshold.
        const auto periodic = RI::RI_Tools::cal_period(blocks, period);
        solver.set_Cs(RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                          world_.comm, periodic, group_rows_, atoms_), threshold);
    }

    // Consume the old distributed W tiles one node at a time. Only the
    // owner retains a node, so memory is bounded independently of width.
    template<class Solver, class W, class Nodes>
    std::size_t set_w(Solver &solver, W &by_time, const Nodes &nodes,
                      int first, double threshold) const
    {
        std::size_t size = 0;
        const std::set<int> none;
        for (int dest = 0; dest < count(first); ++dest)
        {
            const auto node = nodes[first + dest];
            const auto &want = dest == local() ? group_rows_ : none;
            auto w = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                world_.comm, by_time[node], want, atoms_);
            by_time.erase(node);
            if (dest != local()) continue;
            for (const auto &row : w) size += row.second.size();
            solver.set_Ws(w, threshold);
        }
        return size;
    }

    // Exchange completed +/-tau outputs instead of the two Green's functions.
    // Keep one writer for every (I,J,R), visiting tau in the original order.
    template<class Blocks, class Visit>
    void visit(int first, const Blocks &positive, const Blocks &negative, Visit flush) const
    {
        // Preserve the same R owner for every time, including the tail.
        if (!enabled() && tail_ < 0) return flush(first, positive, negative);
        const Blocks none;
        for (int source = 0; source < count(first); ++source)
        {
            const bool send = source == local();
            auto pos = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                world_.comm, send ? positive : none, left_, atoms_);
            auto neg = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                world_.comm, send ? negative : none, left_, atoms_);
            flush(first + source, pos, neg);
        }
    }

  private:
    const MpiCommHandler &world_;
    int nodes_;
    int width_ = 1;
    int tail_ = -1;
    int signs_ = 0;
    int group_size_ = 1;
    MPI_Comm group_ = MPI_COMM_NULL;
    std::set<int> atoms_, left_, group_rows_;
};
} // namespace librpa_int::gw_repro
