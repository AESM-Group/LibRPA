#include "dataset.h"
#include <algorithm>
#include <cstring>
#include <ios>
#include <memory>
#include <string>
#include <vector>

#include "../core/utils_atomic_basis_blacs.h"
#include "../core/meanfield_mpi.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/profiler.h"
#include "../io/stl_io_helper.h"

namespace librpa_int
{

namespace
{

void redistribute_meanfield_eigvecs_kpara(MeanField &mf,
                                          const MpiCommHandler &comm_h,
                                          const KPointBlacsParallelContext &kblacs_ctxt,
                                          const std::string &label,
                                          const int wfc_tag)
{
    if (!kblacs_ctxt.is_initialized())
    {
        throw LIBRPA_RUNTIME_ERROR(label + " k-point BLACS context must be initialized before redistributing eigenvectors");
    }

    using global::ofs_myid;

    const int n_spins = mf.get_n_spins();
    const int n_spinor = mf.get_n_spinor();
    const int n_kpoints = mf.get_n_kpoints();
    const int n_states = mf.get_n_states();
    const int n_aos = mf.get_n_aos();
    if (n_spins <= 0 || n_spinor <= 0 || n_kpoints <= 0 || n_states <= 0 || n_aos <= 0)
        throw LIBRPA_RUNTIME_ERROR(label + " mean-field dimensions must be set before redistributing eigenvectors");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR(label + " k-point BLACS context has inconsistent number of k-points");

    const size_t mat_size = static_cast<size_t>(n_states) * static_cast<size_t>(n_aos);

    const auto erase_wfc = [&mf](int ispin, int ispinor, int ik)
    {
        auto &wfc = mf.get_eigenvectors();
        auto it_spin = wfc.find(ispin);
        if (it_spin == wfc.end()) return;

        auto it_spinor = it_spin->second.find(ispinor);
        if (it_spinor == it_spin->second.end()) return;

        it_spinor->second.erase(ik);
        if (it_spinor->second.empty()) it_spin->second.erase(it_spinor);
        if (it_spin->second.empty()) wfc.erase(it_spin);
    };

    const auto wfc_label = [&label](int ispin, int ispinor, int ik)
    {
        return label + " eigenvector: ispin = " + std::to_string(ispin) +
               " ispinor = " + std::to_string(ispinor) +
               " ik = " + std::to_string(ik);
    };

    // Split wave function into 128 MiB chunks.
    constexpr size_t wfc_chunk_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t wfc_chunk_elems = std::max<size_t>(1, wfc_chunk_bytes / sizeof(cplxdb));
    const auto send_wfc = [&](const cplxdb *buf, int dest)
    {
        for (size_t offset = 0; offset < mat_size; offset += wfc_chunk_elems)
        {
            const int count = static_cast<int>(std::min(wfc_chunk_elems, mat_size - offset));
            MPI_Send(buf + offset, count, mpi_datatype<cplxdb>::value, dest, wfc_tag, comm_h.comm);
        }
    };
    const auto recv_wfc = [&](cplxdb *buf, int source)
    {
        for (size_t offset = 0; offset < mat_size; offset += wfc_chunk_elems)
        {
            const int count = static_cast<int>(std::min(wfc_chunk_elems, mat_size - offset));
            MPI_Recv(buf + offset, count, mpi_datatype<cplxdb>::value, source, wfc_tag, comm_h.comm,
                     MPI_STATUS_IGNORE);
        }
    };

    int n_moved_local = 0;
    for (int ispin = 0; ispin != n_spins; ++ispin)
    {
        for (int ispinor = 0; ispinor != n_spinor; ++ispinor)
        {
            for (int ik = 0; ik != n_kpoints; ++ik)
            {
                auto *wfc_local = mf.find_wfc(ispin, ispinor, ik);
                const int has_local = wfc_local == nullptr ? 0 : 1;

                int n_owners = 0;
                comm_h.allreduce(&has_local, &n_owners, 1, MPI_SUM);
                if (n_owners == 0)
                {
                    throw LIBRPA_RUNTIME_ERROR("missing wave-function data for " + wfc_label(ispin, ispinor, ik));
                }
                if (n_owners > 1)
                {
                    throw LIBRPA_RUNTIME_ERROR("duplicated wave-function data for " + wfc_label(ispin, ispinor, ik));
                }

                const int bad_dim_local =
                    has_local && (wfc_local->nr != n_states || wfc_local->nc != n_aos);
                int bad_dim_any = 0;
                comm_h.allreduce(&bad_dim_local, &bad_dim_any, 1, MPI_MAX);
                if (bad_dim_any)
                {
                    int bad_rank_local = bad_dim_local ? comm_h.myid : -1;
                    int bad_rank = -1;
                    comm_h.allreduce(&bad_rank_local, &bad_rank, 1, MPI_MAX);
                    throw LIBRPA_RUNTIME_ERROR(
                        "wave-function matrix shape must be n_states x n_aos for " +
                        wfc_label(ispin, ispinor, ik) + ", bad rank = " +
                        std::to_string(bad_rank));
                }

                const int source_rank_local = has_local ? comm_h.myid : -1;
                int source_rank = -1;
                comm_h.allreduce(&source_rank_local, &source_rank, 1, MPI_MAX);

                const int dest_rank = kblacs_ctxt.kpoint_blacs_root_global_rank(ik);
                if (dest_rank < 0 || dest_rank >= comm_h.nprocs)
                {
                    throw LIBRPA_RUNTIME_ERROR("invalid destination rank for " +
                                              wfc_label(ispin, ispinor, ik));
                }

                if (source_rank != dest_rank)
                {
                    if (comm_h.myid == source_rank)
                    {
                        send_wfc(wfc_local->c, dest_rank);
                        erase_wfc(ispin, ispinor, ik);
                        ++n_moved_local;
                    }
                    else if (comm_h.myid == dest_rank)
                    {
                        ComplexMatrix wfc_recv(n_states, n_aos, false);
                        recv_wfc(wfc_recv.c, source_rank);
                        mf.get_eigenvectors()[ispin][ispinor][ik] = std::move(wfc_recv);
                    }
                }
            }
        }
    }

    int n_moved_total = 0;
    comm_h.allreduce(&n_moved_local, &n_moved_total, 1, MPI_SUM);
    ofs_myid << "Redistributed " << n_moved_total << " " << label
             << " eigenvector matrix blocks to k-point BLACS roots" << std::endl;
}

} // namespace

Dataset::Dataset(MPI_Comm comm, const bool input_blacs_matloc_row_major)
    : input_blacs_matloc_row_major_(input_blacs_matloc_row_major),
      comm_blacs_coul_initialized_(false),
      coul_blacs2ap_redistributed_(false),
      eigvecs_kpara_redistributed_(false),
      eigvecs_kpara_2d_redistributed_(false),
      band_eigvecs_kpara_2d_redistributed_(false),
      comm_h(comm, true),
      blacs_h(comm),
      scfk_blacs_ctxt(),
      bandk_blacs_ctxt(),
      comm_coul_h(),
      comm_coul_inter_q_h(),
      comm_coul_intra_q_h(),
      blacs_coul_intra_q_h(),
      desc_coul_intra_q(),
      desc_wfc(),
      desc_wfc_kb(),
      desc_wfc_kb_full(),
      desc_band_wfc_kb(),
      desc_band_wfc_kb_full(),
      desc_abf(),
      desc_abf_shrink(),
      atpairs_local(), atpairs_unique_all(),
      Rs_local(),
      basis_wfc(),
      basis_aux(),
      basis_aux_shrink(),
      basis_convention(),
      spg_symops(),
      symmetry_context(),
      atoms(),
      pbc(),
      kfrac_band_list(),
      sinvS(),
      mf(),
      velocity_matrix(),
      mf_band(),
      band_data_id(0),
      is_band_data_set(false),
      is_band_calc_done(false),
      tfg(),
      cs_data(),
      cs_data_shrink(),
      vq(), vq_cut(),
      vq_lbrow(-1),  vq_ubrow(-1), vq_lbcol(-1), vq_ubcol(-1),
      vq_block_loc(), vq_cut_block_loc(),
      epsmacs_imagfreq(),
      omegas_imagfreq(),
      p_headwing(nullptr),
      p_exx(nullptr),
      p_chi0(nullptr),
      p_g0w0(nullptr)
{
    basis_wfc.label = "WFC";
    basis_aux.label = "AUX";
    basis_aux_shrink.label = "AUXSHRINK";
    blacs_h.init();
    // TODO more flexible process grid initialization
    blacs_h.set_square_grid();
}

void Dataset::free()
{
    finalize_comm_blacs_coul();
    desc_wfc_kb.reset_handler();
    desc_wfc_kb_full.reset_handler();
    desc_band_wfc_kb.reset_handler();
    desc_band_wfc_kb_full.reset_handler();
    bandk_blacs_ctxt.finalize();
    scfk_blacs_ctxt.finalize();
}

void Dataset::invalidate_compute_objects()
{
    symmetry_context.clear();
    // p_headwing.reset();
    // The native head/wing full-BZ frame was differentiated from the same inputs
    // these compute objects depend on, and `make_analytic_headwing` selects it on
    // `headwing_full_bz_ready` alone. A run that arms the frame without building
    // the optical object (`prepare_optical = false`, the cRPA native route) leaves
    // `p_headwing` empty, so the `p_headwing` early return in
    // `initialize_ds_headwing` does not hide a stale frame from the next task on
    // the same handler. Drop the frame here, with the other per-input state.
    // The frame and the optical object must go together. `diele_func` keeps the
    // velocity container to rebuild the wing later, so dropping the buffer while
    // `p_headwing` survives turns the next `cal_wing` into a dimension-mismatch
    // error instead of a rebuild: the stored container no longer holds the
    // entries that object was built from.
    invalidate_native_headwing_frame();
    p_exx.reset();
    p_chi0.reset();
    p_g0w0.reset();
    is_band_calc_done = false;
}

void Dataset::initialize_comm_blacs_coul(const bool use_shrink_basis)
{
    using std::cout;
    using std::endl;
    using global::ofs_myid;
    // Already initialized, do not do it again since 2D blocks may have been released.
    // To run it again, manually finalize it first
    if (comm_blacs_coul_initialized_) return;
    // Check if local Coulomb matrices are available on one of the processes
    const int has_coul = (vq_block_loc.size() > 0 || vq_cut_block_loc.size() > 0);
    int has_coul_somewhere;
    comm_h.allreduce(&has_coul, &has_coul_somewhere, 1, MPI_MAX);
    if (has_coul_somewhere == 0)
    {
        // No process has Coulomb local blocks, data not parsed
        // NOTE: this immediate return may be changed in the future,
        //       depending on how we want to use the block-cyclic local matrices.
        return;
    }

    global::profiler.start(__FUNCTION__);
    const auto &target_basis = use_shrink_basis ? this->basis_aux_shrink : this->basis_aux;
    if (!target_basis.initialized())
    {
        throw LIBRPA_RUNTIME_ERROR("Auxiliary basis must be set first");
    }

    // Below we try to restore the two-level parallel distribution of matrices from input
    MPI_Comm comm_coul;
    MPI_Comm_split(comm_h.comm, has_coul, comm_h.myid, &comm_coul);
    if (has_coul)
        comm_coul_h.reset_comm(comm_coul, true);
    else
        MPI_Comm_free(&comm_coul);

    ofs_myid << "Initializing Coulomb BLACS communicators, context and array descriptor" << endl;
    if (comm_coul_h.is_initialized())
    {
        MPI_Comm comm_intra_q, comm_inter_q;
        const auto &block_loc = vq_block_loc.size() > 0? vq_block_loc : vq_cut_block_loc;
        std::vector<int> iqs;
        for (const auto &[q, _]: block_loc)
            iqs.emplace_back(this->pbc.get_k_index_ibz(q));
        // Assuming q-points are correctly grouped among the processes,
        // we use the first q-point index to identify different groups
        std::sort(iqs.begin(), iqs.end());
        MPI_Comm_split(comm_coul_h.comm, iqs[0], comm_coul_h.myid, &comm_intra_q);
        comm_coul_intra_q_h.reset_comm(comm_intra_q, true);
        ofs_myid << "Coulomb intra-q comm/myid/nprocs: "
                 << comm_coul_intra_q_h.comm << " "
                 << comm_coul_intra_q_h.myid << " "
                 << comm_coul_intra_q_h.nprocs << endl;
        MPI_Comm_split(comm_coul_h.comm, comm_coul_intra_q_h.myid, comm_coul_h.myid, &comm_inter_q);
        comm_coul_inter_q_h.reset_comm(comm_inter_q, true);
        ofs_myid << "Coulomb inter-q comm/myid/nprocs: "
                 << comm_coul_inter_q_h.comm << " "
                 << comm_coul_inter_q_h.myid << " "
                 << comm_coul_inter_q_h.nprocs << endl;
    }
    // Till now, the communicators are initialized.
    // Now try to restore the BLACS context and the array descriptor
    if (comm_coul_intra_q_h.is_initialized())
    {
        const int myid = comm_coul_intra_q_h.myid;
        const int nprocs = comm_coul_intra_q_h.nprocs;
        std::vector<int> lbrow_all(nprocs, 0), lbcol_all(nprocs, 0);
        lbrow_all[myid] = vq_lbrow;
        lbcol_all[myid] = vq_lbcol;
        comm_coul_intra_q_h.allreduce(MPI_IN_PLACE, lbrow_all.data(), nprocs, MPI_SUM);
        comm_coul_intra_q_h.allreduce(MPI_IN_PLACE, lbcol_all.data(), nprocs, MPI_SUM);
        ofs_myid << "Collected lbrow: " << lbrow_all << endl;
        ofs_myid << "Collected lbcol: " << lbcol_all << endl;
        // Get number of rows and columns, as well as the process which stores the head of the matrix
        int nprows = 0, npcols = 0, myid_src = 0;
        for (int pid = 0; pid < nprocs; pid++)
        {
            if (lbrow_all[pid] == 0)
            {
                npcols++;
                if (lbcol_all[pid] == 0) myid_src = pid;
            }
            if (lbcol_all[pid] == 0) nprows++;
        }
        // Checking the boundary of the first two processes for the 2D layout
        CTXT_LAYOUT layout = CTXT_LAYOUT::R;
        if (nprocs > 1)
        {
            if (lbrow_all[0] != lbrow_all[1]) layout = CTXT_LAYOUT::C;
        }
        ofs_myid << "Coulomb BLACS context nprows/npcols/layout: " << nprows << " " << npcols;
        if (layout == CTXT_LAYOUT::C)
            ofs_myid << " column-major" << endl;
        else
            ofs_myid << " row-major" << endl;
        blacs_coul_intra_q_h.reset_comm(comm_coul_intra_q_h.comm, true);
        blacs_coul_intra_q_h.set_grid(nprows, npcols, layout);
        // Now we have restored the BLACS communicator

        // Set up the array descriptor.
        // Decide the row and column blocks size
        int nbrows = vq_ubrow - vq_lbrow;
        int nbcols = vq_ubcol - vq_lbcol;
        int mb, nb;
        comm_coul_intra_q_h.allreduce(&nbrows, &mb, 1, MPI_MAX);
        comm_coul_intra_q_h.allreduce(&nbcols, &nb, 1, MPI_MAX);
        ofs_myid << "Coulomb array descriptor block size (mb/nb): " << mb << " " << nb << endl;
        int irsrc = 0, icsrc = 0;
        blacs_coul_intra_q_h.get_pcoord(myid_src, irsrc, icsrc);
        ofs_myid << "Coulomb array descriptor source pid (ir/ic): " << irsrc << " " << icsrc << endl;
        desc_coul_intra_q.reset_handler(blacs_coul_intra_q_h);
        const int n_aux = target_basis.nb_total;
        desc_coul_intra_q.init(n_aux, n_aux, mb, nb, irsrc, icsrc);
    }

    ofs_myid << "comm_coul_h.is_initialized() = " << std::boolalpha << comm_coul_h.is_initialized() << std::endl;

    if (comm_coul_h.is_initialized())
    {
        if (comm_coul_h.is_root())
        {
            cout << "BLACS environment of 2D Coulomb matrices is restored" << endl;
        }
        comm_coul_h.barrier();
        for (int pid = 0; pid < comm_coul_h.nprocs; pid++)
        {
            // if (pid == comm_coul_h.myid)
            // {
            //     std::cout << blacs_coul_intra_q_h.info() << std::endl;
            // }
            comm_coul_h.barrier();
        }
    }

    comm_blacs_coul_initialized_ = true;
    global::profiler.stop(__FUNCTION__);
}

void Dataset::redistribute_coulomb_blacs2ap(const bool require_all_bare_q,
                                            const bool require_all_cut_q,
                                            const bool use_shrink_basis)
{
    using std::endl;
    using global::ofs_myid;
    using global::profiler;

    const auto check_full_q = [this](const std::size_t count, const char *label) {
        if (count != 0 && count != this->pbc.klist_coul.size())
            throw LIBRPA_RUNTIME_ERROR(
                std::string(label) + " 2D Coulomb block input has " + std::to_string(count) +
                " q-points, expected " + std::to_string(this->pbc.klist_coul.size()));
    };

    const int local_pending_bare = vq_block_loc.empty() ? 0 : 1;
    const int local_pending_cut = vq_cut_block_loc.empty() ? 0 : 1;
    int any_pending_bare = 0, any_pending_cut = 0;
    comm_h.allreduce(&local_pending_bare, &any_pending_bare, 1, MPI_MAX);
    comm_h.allreduce(&local_pending_cut, &any_pending_cut, 1, MPI_MAX);

    if (!any_pending_bare && !any_pending_cut)
    {
        if (coul_blacs2ap_redistributed_)
        {
            if (require_all_bare_q) check_full_q(redistributed_vq_q_count_, "Bare");
            if (require_all_cut_q) check_full_q(redistributed_vq_cut_q_count_, "Cut");
        }
        return;
    }

    auto count_pending_q = [&](const std::map<Vector3_Order<double>, Matz> &block_loc,
                               const char *label) -> std::size_t
    {
        const std::size_t n_coul = this->pbc.klist_coul.size();
        std::vector<int> present(n_coul, 0);
        int invalid_q = 0;
        for (const auto &[q, _] : block_loc)
        {
            const int idx = this->pbc.get_k_index_ibz(q);
            if (idx < 0 || static_cast<std::size_t>(idx) >= n_coul)
                invalid_q = 1;
            else
                present[static_cast<std::size_t>(idx)] = 1;
        }
        int any_invalid_q = 0;
        comm_h.allreduce(&invalid_q, &any_invalid_q, 1, MPI_MAX);
        if (any_invalid_q)
            throw LIBRPA_RUNTIME_ERROR(
                std::string(label) +
                " 2D Coulomb block input contains a non-representative q-point");
        if (n_coul > 0)
            comm_h.allreduce(MPI_IN_PLACE, present.data(), static_cast<int>(n_coul), MPI_MAX);
        return static_cast<std::size_t>(std::count(present.begin(), present.end(), 1));
    };

    // Validate required q-point coverage before initializing communicators or
    // consuming source maps so a rejected call leaves pending input intact for retry.
    const std::size_t next_bare_q_count =
        any_pending_bare ? count_pending_q(vq_block_loc, "Bare") : redistributed_vq_q_count_;
    const std::size_t next_cut_q_count =
        any_pending_cut ? count_pending_q(vq_cut_block_loc, "Cut") : redistributed_vq_cut_q_count_;
    if (require_all_bare_q) check_full_q(next_bare_q_count, "Bare");
    if (require_all_cut_q) check_full_q(next_cut_q_count, "Cut");

    const auto &target_basis = use_shrink_basis ? this->basis_aux_shrink : this->basis_aux;
    auto &target_desc = use_shrink_basis ? this->desc_abf_shrink : this->desc_abf;
    if (!target_basis.initialized())
        throw LIBRPA_RUNTIME_ERROR("Selected auxiliary basis must be set before block redistribution");

    // If previous blocks were already redistributed, refresh BLACS communicators
    // for the newly arrived block input while preserving current local bounds and
    // untouched family counts.
    if (comm_blacs_coul_initialized_)
    {
        const int saved_lbrow = vq_lbrow, saved_ubrow = vq_ubrow;
        const int saved_lbcol = vq_lbcol, saved_ubcol = vq_ubcol;
        const std::size_t saved_bare = redistributed_vq_q_count_;
        const std::size_t saved_cut = redistributed_vq_cut_q_count_;
        finalize_comm_blacs_coul();
        vq_lbrow = saved_lbrow;
        vq_ubrow = saved_ubrow;
        vq_lbcol = saved_lbcol;
        vq_ubcol = saved_ubcol;
        redistributed_vq_q_count_ = saved_bare;
        redistributed_vq_cut_q_count_ = saved_cut;
    }

    initialize_comm_blacs_coul(use_shrink_basis);
    profiler.start(__FUNCTION__);
    const int n_aux = target_basis.nb_total;
    if (n_aux > 0 && (!target_desc.is_initialized() || target_desc.m() != n_aux ||
                      target_desc.n() != n_aux))
    {
        target_desc.reset_handler(blacs_h);
        target_desc.init_1b1p(n_aux, n_aux, 0, 0);
    }
    const int same_shape_blacs = comm_coul_intra_q_h.is_initialized() &&
                                 blacs_h.nprows == blacs_coul_intra_q_h.nprows &&
                                 blacs_h.npcols == blacs_coul_intra_q_h.npcols &&
                                 blacs_h.layout == blacs_coul_intra_q_h.layout;
    int same_shape_blacs_all;
    comm_h.allreduce(&same_shape_blacs, &same_shape_blacs_all, 1, MPI_MIN);
    const int same_desc = comm_coul_intra_q_h.is_initialized() &&
                          target_desc.m() == desc_coul_intra_q.m() &&
                          target_desc.n() == desc_coul_intra_q.n() &&
                          target_desc.mb() == desc_coul_intra_q.mb() &&
                          target_desc.nb() == desc_coul_intra_q.nb() &&
                          target_desc.irsrc() == desc_coul_intra_q.irsrc() &&
                          target_desc.icsrc() == desc_coul_intra_q.icsrc();
    int same_desc_all;
    comm_h.allreduce(&same_desc, &same_desc_all, 1, MPI_MIN);

    const int n_comms_q = comm_coul_inter_q_h.nprocs;
    int n_comms_q_min, n_comms_q_max;
    comm_h.allreduce(&n_comms_q, &n_comms_q_min, 1, MPI_MIN);
    comm_h.allreduce(&n_comms_q, &n_comms_q_max, 1, MPI_MAX);
    // No block matrix data parsed, no need to redistribute
    if (n_comms_q_max == 0)
    {
        profiler.stop(__FUNCTION__);
        return;
    }

    // Major for communication with p?gemr2d
    const MAJOR major_comm = MAJOR::COL;
    std::map<Vector3_Order<double>, Matz> vq_redist;
    std::map<Vector3_Order<double>, Matz> vq_cut_redist;
    if (n_comms_q_min == 0 || n_comms_q_max > 1 || !same_shape_blacs_all || !same_desc_all)
    {
        auto mat_local = init_local_mat<cplxdb>(target_desc, major_comm);
        Matz dummy_dst(1, 1, major_comm);
        for (int i_comm_q = 0; i_comm_q < n_comms_q_max; i_comm_q++)
        {
            const bool in_inter_q_comm = comm_coul_inter_q_h.comm != MPI_COMM_NULL;
            const bool is_source_q_group =
                in_inter_q_comm && comm_coul_inter_q_h.myid == i_comm_q;
            std::vector<int> desc(9, n_aux);
            desc[6] = 0;
            desc[7] = 0;
            if (is_source_q_group)
            {
                // source, copy the descriptor
                desc = std::vector<int>(desc_coul_intra_q.desc, desc_coul_intra_q.desc + 9);
            }
            else
            {
                // not source, use a dummy descriptor: dtype = 1, ctxt = -1;
                desc[0] = 1;
                desc[1] = -1;
            }
            std::vector<std::pair<std::map<Vector3_Order<double>, Matz>&, std::map<Vector3_Order<double>, Matz>&>>
                vq_src_dist_pair{ { vq_block_loc, vq_redist}, {vq_cut_block_loc, vq_cut_redist} };
            for (auto &[vq_src, vq_dst]: vq_src_dist_pair)
            {
                // Get the number and coordinates of q-points for this communicator
                int nq_this = is_source_q_group ? static_cast<int>(vq_src.size()) : 0;
                if (in_inter_q_comm) comm_coul_inter_q_h.bcast(&nq_this, 1, i_comm_q);
                // Let processes out of comm_coul know what are going to be processed
                int pid_comm_coul_root_in_global = -1;
                if (comm_coul_h.is_initialized() && comm_coul_h.myid == 0)
                    pid_comm_coul_root_in_global = comm_h.myid;
                comm_h.allreduce(MPI_IN_PLACE, &pid_comm_coul_root_in_global, 1, MPI_MAX);
                if (n_comms_q_min == 0) comm_h.bcast(&nq_this, 1, pid_comm_coul_root_in_global);
                if (nq_this < 1) continue;
                ofs_myid << "vq_src nq_this for i_inter_q " << i_comm_q << " = " << nq_this << endl; 
                ofs_myid << "Array desc for source         : " << desc << endl;
                ofs_myid << "Array desc for dest (target)  : " << target_desc.info_desc() << endl;
                std::vector<double> qs(nq_this * 3);
                std::map<int, Matz> mat_q;
                if (is_source_q_group)
                {
                    int iq = 0;
                    for (const auto &[q, mat]: vq_src)
                    {
                        qs[iq * 3] = q.x;
                        qs[iq * 3 + 1] = q.y;
                        qs[iq * 3 + 2] = q.z;
                        mat_q[iq] = mat;
                        iq++;
                    }
                    vq_src.clear();
                }
                else
                {
                    // Dummy matrix with non-null buffer for p?gemr2d
                    for (int iq = 0; iq < nq_this; iq++)
                        mat_q[iq] = Matz(1, 1, major_comm);
                }
                if (in_inter_q_comm) comm_coul_inter_q_h.bcast(qs.data(), nq_this * 3, i_comm_q);
                if (n_comms_q_min == 0) comm_h.bcast(qs.data(), nq_this * 3, pid_comm_coul_root_in_global);
                ofs_myid << "broadcasting coulomb matrices on q-points: " << qs << endl; 
                for (int iq = 0; iq < nq_this; iq++)
                {
                    const auto &mat_lo_src = mat_q.at(iq);
                    const cplxdb *src_ptr =
                        mat_lo_src.size() > 0 ? mat_lo_src.ptr() : dummy_dst.ptr();
                    cplxdb *dst_ptr = mat_local.size() > 0 ? mat_local.ptr() : dummy_dst.ptr();
                    ScalapackConnector::pgemr2d(n_aux, n_aux, src_ptr, 1, 1, desc.data(),
                                                dst_ptr, 1, 1, target_desc.desc,
                                                blacs_h.ictxt);
                    Vector3_Order<double> q{qs[iq*3], qs[iq*3+1], qs[iq*3+2]};
                    vq_dst[q] = mat_local.copy();
                    mat_q.erase(iq);
                }
            }
        }
    }
    else
    {
        vq_redist = std::move(vq_block_loc);
        vq_cut_redist = std::move(vq_cut_block_loc);
        vq_block_loc.clear();
        vq_cut_block_loc.clear();
    }
    // Till now, every process has Coulomb matrices at all supplied q-points, but only one BLACS block
    ofs_myid << "vq_redist size after pzgemr2d    : " << vq_redist.size() << endl;
    ofs_myid << "vq_cut_redist size after pzgemr2d: " << vq_cut_redist.size() << endl;
    if (any_pending_bare)
    {
        vq.clear();
        redistributed_vq_q_count_ = vq_redist.size();
    }
    if (any_pending_cut)
    {
        vq_cut.clear();
        redistributed_vq_cut_q_count_ = vq_cut_redist.size();
    }

    // Step 2: redistribute BLACS 2D layout to atom-pair layout, and copy from column-major Matz to ComplexMatrix
    IndexScheduler sched;
    ofs_myid << "atpairs_unique_all:" << this->atpairs_unique_all << endl;
    sched.init(this->atpairs_unique_all, target_basis, target_basis, target_desc, false);
    std::vector<std::pair<std::map<Vector3_Order<double>, Matz> &, atpair_k_cplx_mat_t &>>
        vq_src_dst_pair{{vq_redist, vq}, {vq_cut_redist, vq_cut}};
    // both bare and cut coulomb
    for (auto &[vq_src, vq_dst]: vq_src_dst_pair)
    {
        for (auto it_q = vq_src.begin(); it_q != vq_src.end();)
        {
            const auto &q = it_q->first;
            const auto &mat_loc = it_q->second;
            auto IJmap = get_ap_map_from_blacs_dist_scheduler(mat_loc, sched, target_basis, target_basis, target_desc);
            for (auto it_ap = IJmap.begin(); it_ap != IJmap.end();)
            {
                const auto IJ = it_ap->first;
                const auto I = IJ.first;
                const auto n_I = target_basis[I];
                const auto J = IJ.second;
                const auto n_J = target_basis[J];
                auto &cmat_new = vq_dst[I][J][q];
                cmat_new = std::make_shared<ComplexMatrix>(n_I, n_J);
                const size_t n = n_I * n_J;
                auto &matz = it_ap->second;
                assert(as_size(matz.nr()) == n_I);
                assert(as_size(matz.nc()) == n_J);
                matz.swap_to_row_major();
                memcpy(cmat_new->c, matz.ptr(), n * sizeof(cplxdb));
                assert(as_size(matz.nr()) == n_I);
                assert(as_size(matz.nc()) == n_J);
                assert(as_size(matz.size()) == n);
                it_ap = IJmap.erase(it_ap);
            }
            it_q = vq_src.erase(it_q);
        }
    }

    coul_blacs2ap_redistributed_ = true;
    profiler.stop(__FUNCTION__);
}

void Dataset::redistribute_eigvecs_kpara()
{
    if (eigvecs_kpara_redistributed_) return;
    using global::profiler;
    profiler.start(__FUNCTION__);

    redistribute_meanfield_eigvecs_kpara(mf, comm_h, scfk_blacs_ctxt, "SCF", 19317);
    eigvecs_kpara_redistributed_ = true;
    profiler.stop(__FUNCTION__);
}

void Dataset::redistribute_band_eigvecs_kpara()
{
    using global::profiler;
    profiler.start(__FUNCTION__);

    initialize_band_kblacs_wfc_layout();

    redistribute_meanfield_eigvecs_kpara(mf_band, comm_h, bandk_blacs_ctxt, "band-path", 19318);
    profiler.stop(__FUNCTION__);
}

void Dataset::initialize_band_kblacs_wfc_layout()
{
    const int n_kpoints = mf_band.get_n_kpoints();
    if (n_kpoints <= 0)
        throw LIBRPA_RUNTIME_ERROR(
            "band-path mean-field dimensions must be set before initializing k-BLACS");

    if (!bandk_blacs_ctxt.is_initialized() || bandk_blacs_ctxt.n_kpoints() != n_kpoints)
    {
        if (bandk_blacs_ctxt.is_initialized())
        {
            desc_band_wfc_kb.reset_handler();
            desc_band_wfc_kb_full.reset_handler();
            bandk_blacs_ctxt.finalize();
        }
        KPointBlacsProcessShape bandk_blacs_shape;
        bandk_blacs_shape.favor_square_blacs_grid = true;
        bandk_blacs_ctxt.init(bandk_blacs_shape, comm_h.comm, n_kpoints);
    }
    const int block_ao = get_capped_blacs_block_size(
        mf_band.get_n_aos(), wfc_gemm_block_size_opt, bandk_blacs_ctxt.blacs_h);
    const int block_band = get_capped_blacs_block_size(
        mf_band.get_n_states(), wfc_gemm_block_size_opt, bandk_blacs_ctxt.blacs_h);
    desc_band_wfc_kb = bandk_blacs_ctxt.create_array_desc(
        mf_band.get_n_aos(), mf_band.get_n_states(), block_ao, block_band);
    desc_band_wfc_kb_full = bandk_blacs_ctxt.create_array_desc(
        mf_band.get_n_aos(), mf_band.get_n_states(), mf_band.get_n_aos(),
        mf_band.get_n_states());
}

void Dataset::reset_band_eigvecs_kpara_state()
{
    band_eigvecs_kpara_2d_redistributed_ = false;
    desc_band_wfc_kb.reset_handler();
    desc_band_wfc_kb_full.reset_handler();
    if (bandk_blacs_ctxt.is_initialized()) bandk_blacs_ctxt.finalize();
}

void Dataset::invalidate_native_headwing_frame()
{
    // The optical object is rebuilt from `velocity_matrix`, but the native route
    // also keeps an expanded full-BZ frame and its repacked velocity. A rebuild
    // would select those unless they go with the object.
    p_headwing.reset();
    headwing_full_bz_mf = MeanField{};
    headwing_full_bz_pbc = PeriodicBoundaryData{};
    headwing_full_bz_velocity.clear();
    headwing_full_bz_ready = false;
}

void Dataset::redistribute_eigvecs_kpara_2d()
{
    if (eigvecs_kpara_2d_redistributed_) return;
    global::profiler.start(__FUNCTION__);
    // Public C/API input remains dense. Move each matrix to its owning k-group
    // root, then convert it once into the permanent compute layout.
    redistribute_meanfield_eigvecs_kpara(mf, comm_h, scfk_blacs_ctxt, "SCF", 19319);
    redistribute_meanfield_eigvecs_kblacs(
        mf, scfk_blacs_ctxt, desc_wfc_kb_full, desc_wfc_kb, "SCF");
    eigvecs_kpara_redistributed_ = true;
    eigvecs_kpara_2d_redistributed_ = true;
    global::profiler.stop(__FUNCTION__);
}

void Dataset::redistribute_band_eigvecs_kpara_2d()
{
    if (band_eigvecs_kpara_2d_redistributed_) return;
    global::profiler.start(__FUNCTION__);
    initialize_band_kblacs_wfc_layout();
    redistribute_meanfield_eigvecs_kpara(
        mf_band, comm_h, bandk_blacs_ctxt, "band-path", 19320);
    redistribute_meanfield_eigvecs_kblacs(
        mf_band, bandk_blacs_ctxt, desc_band_wfc_kb_full, desc_band_wfc_kb,
        "band-path");
    band_eigvecs_kpara_2d_redistributed_ = true;
    global::profiler.stop(__FUNCTION__);
}

void Dataset::finalize_comm_blacs_coul()
{
    if (!comm_blacs_coul_initialized_) return;
    global::profiler.start(__FUNCTION__);
    desc_coul_intra_q.reset_handler();
    blacs_coul_intra_q_h.reset_comm();
    comm_coul_inter_q_h.free_comm();
    comm_coul_intra_q_h.free_comm();
    comm_coul_h.free_comm();
    comm_blacs_coul_initialized_ = false;
    coul_blacs2ap_redistributed_ = false;
    redistributed_vq_q_count_ = 0;
    redistributed_vq_cut_q_count_ = 0;
    vq_lbrow = vq_ubrow = vq_lbcol = vq_ubcol = -1;
    global::profiler.stop(__FUNCTION__);
}

}
