#include "RI/ri/LRI.h"
#include "RI/parallel/Parallel_LRI_Equally_Weighted.h"
#include <cmath>
#include <cstring>
#include <complex>
#include <fstream>
#include <type_traits>
#ifdef LIBRI_LOCAL_MKL
#include <mkl_service.h>
#endif

template<typename Scalar>
void check(const char *output, int natoms, int rank, int size, bool split_columns, int cells)
{
    const int half = cells / 2;
    using RI::Label::ab;
    using Pair = std::pair<int, std::array<int,1>>;
    using Blocks = std::map<int, std::map<Pair, RI::Tensor<Scalar>>>;
    const auto &all = RI::Label::array_ab_ab;
    const std::vector<RI::Label::ab_ab> labels(all.begin(), all.end());
    RI::LRI<int,int,1,Scalar> lri;
    lri.cal_mode = RI::LRI_Cal_Mode::CPU_fine_grained_lock;
    std::map<int, std::array<double, 1>> atoms;
    std::map<int, std::size_t> weights;
    for (int i = 0; i < natoms; ++i)
    {
        atoms[i] = {0.4 * i};
        weights[i] = 3;
    }
    // Keep the serial reference on the original decomposition.
    if (size > 1 || cells == 1)
        lri.parallel = std::make_shared<RI::Parallel_LRI_Equally_Weighted<int, int, 1, Scalar>>(
            weights, true, split_columns);
#if defined(LIBRI_HAS_CONTRACTION_THREADS) && defined(LIBRI_LOCAL_MKL)
    const int old = mkl_get_max_threads();
    if (cells == 1)
        lri.parallel->contraction_threads = std::max(old, omp_get_max_threads());
#endif
    lri.set_parallel(MPI_COMM_WORLD, atoms, {{{1.}}}, {cells}, labels);
    for(const auto label: RI::Label::array_ab)
    {
        Blocks blocks;
        for(int i=0; i<natoms; ++i)
            for(int j=0; j<natoms; ++j)
                for(int r=-half; r<=half; ++r)
                {
                    const int seed=15*i+5*j+r+2+47*int(label);
                    if (seed%13 == 7 || seed%size != rank) continue;
                    RI::Tensor<Scalar> t(label==ab::a || label==ab::b ?
                        RI::Shape_Vector{3,3,3} : RI::Shape_Vector{3,3});
                    for(size_t c=0; c<t.data->size(); ++c)
                    {
                        const double x=(1+seed)*0.31+(1+c)*0.13;
                        if constexpr(std::is_same_v<Scalar,double>)
                            (*t.data)[c]=std::sin(x);
                        else
                            (*t.data)[c]={std::sin(x),std::cos(x*0.71)};
                    }
                    blocks[i][{j,{r}}] = std::move(t);
                }
        lri.set_tensors_map2(blocks, {label});
    }
    std::ofstream os;
    if (rank == 0)
    {
        os.exceptions(std::ios::failbit | std::ios::badbit);
        const bool first = cells == 5 && natoms == 3 && !split_columns;
        os.open(output, std::ios::binary | (first ? std::ios::trunc : std::ios::app));
    }
    const auto save = [&](const Blocks &blocks) {
        // Each (I,J,R) has one writer. Check that property before collecting
        // the bytes, so a floating-point reduction cannot mask split outputs.
        const int count = natoms * natoms * cells;
        std::vector<int> writers(count, 0);
        std::vector<unsigned char> data(count * 9 * sizeof(Scalar), 0);
        for (const auto &[i, row] : blocks)
            for (const auto &[key, t] : row)
            {
                const int j = key.first;
                const int r = key.second[0];
                if (i < 0 || i >= natoms || j < 0 || j >= natoms || r < -half || r > half ||
                    t.data->size() != 9 || !std::isfinite(t.norm(2)))
                    throw std::runtime_error("invalid output block");
                const int id = cells * (i * natoms + j) + r + half;
                ++writers[id];
                std::memcpy(data.data() + id * 9 * sizeof(Scalar), t.ptr(), 9 * sizeof(Scalar));
            }
        MPI_Allreduce(MPI_IN_PLACE, writers.data(), count, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        bool any = false;
        for (int n : writers)
        {
            if (n > 1) throw std::runtime_error("multiple owners of one output block");
            any |= n == 1;
        }
        if (!any) throw std::runtime_error("empty contraction");
        MPI_Allreduce(MPI_IN_PLACE, data.data(), static_cast<int>(data.size()), MPI_UNSIGNED_CHAR,
                      MPI_BOR, MPI_COMM_WORLD);
        if (rank == 0)
        {
            os.write(reinterpret_cast<const char *>(writers.data()), count * sizeof(int));
            os.write(reinterpret_cast<const char *>(data.data()), data.size());
        }
    };
    for(const auto label:labels) {
        Blocks blocks;
        lri.cal_loop3({label}, blocks);
        save(blocks);
    }
    Blocks accumulated;
    lri.cal_loop3(labels, accumulated, Scalar(-1));
    lri.cal_loop3(labels, accumulated, Scalar(0.37));
    save(accumulated);
    // A few independent labels use the small-cell queue. Test both
    // scale factors and the order relative to a pre-existing output.
    if (cells == 1)
    {
        for (std::size_t i = 0; i < labels.size(); i += 4)
        {
            const auto end = std::min(labels.size(), i + 4);
            const std::vector<RI::Label::ab_ab> batch(labels.begin() + i, labels.begin() + end);
            lri.cal_loop3(batch, accumulated, Scalar(0.39));
            lri.cal_loop3(batch, accumulated, Scalar(-1));
            save(accumulated);
        }
    }
#if defined(LIBRI_HAS_CONTRACTION_THREADS) && defined(LIBRI_LOCAL_MKL)
    if (mkl_get_max_threads() != old) throw std::runtime_error("MKL setting leaked");
#endif
}

int main(int argc, char **argv)
{
    if(argc!=3) return 2;
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // Three atoms exercise relative-cell splitting at four ranks. Two atoms
    // exercise the whole-pair case with the same number of ranks.
    for (int natoms : {3, 2})
    {
        // A symmetry-reduced set can also split only the output columns.
        for (bool columns : {false, true})
        {
            for (int cells : {5, 1})
            {
                check<double>(argv[1], natoms, rank, size, columns, cells);
                check<std::complex<double>>(argv[2], natoms, rank, size, columns, cells);
            }
        }
    }
    MPI_Finalize();
}
