#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../reader/localized_operator_io.h"
#include "../../src/utils/constants.h"

namespace
{
using librpa_int::cplxdb;
using librpa_int::LocalizedAoOperators;
using librpa_int::LocalizedMatrix;
using librpa_int::MAJOR;
using librpa_int::Matz;
using librpa_int::Vector3_Order;

void require(const bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

std::string format_serial_reference(const LocalizedMatrix& blocks,
                                    const std::set<Vector3_Order<int>>& support, const int n,
                                    const double scale, const int iteration, const int precision,
                                    const bool modern, const int spin_directions = 1,
                                    const int spin_index = 1)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    if (modern)
    {
        out << " --- Ionic Step " << iteration << " ---\n"
            << " # print H matrix in real space H(R)\n"
            << ' ' << spin_directions << " # number of spin directions\n " << spin_index
            << " # spin index\n " << n << " # number of localized basis\n " << support.size()
            << " # number of Bravais lattice vector R\n\n # CSR Format\n";
    }
    else
    {
        out << "STEP: " << iteration << "\nMatrix Dimension of H(R): " << n
            << "\nMatrix number of H(R): " << support.size() << '\n';
    }
    out << std::setprecision(precision) << std::scientific;
    for (const auto& r : support)
    {
        const auto found = blocks.find(r);
        out << r.x << ' ' << r.y << ' ' << r.z << ' ' << n * n << '\n';
        if (modern) out << " # CSR values\n";
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
            {
                const auto z = found == blocks.end() ? cplxdb{} : found->second(i, j) * scale;
                out << '(' << z.real() << ',' << z.imag() << ") ";
            }
        out << '\n';
        if (modern) out << " # CSR column indices\n";
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) out << j << ' ';
        out << '\n';
        if (modern) out << " # CSR row pointers\n";
        for (int i = 0; i <= n; ++i) out << i * n << ' ';
        out << '\n';
    }
    return out.str();
}

std::string read_bytes(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

Matz make_block(const int n, const int seed)
{
    Matz block(n, n, MAJOR::ROW);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            block(i, j) = cplxdb{0.01 * ((i + 3 * j + seed) % 19 - 9),
                                 0.005 * ((2 * i - j + seed) % 17 - 8)};
    return block;
}
}  // namespace

int main()
{
    try
    {
        // Dimension 257 crosses the 256-row ordered_text_rows batch boundary.
        // Five translations with one missing H(R) block in the modern support union.
        constexpr int n = 257;
        const Vector3_Order<int> r_present[4] = {{-1, 0, 0}, {0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
        const Vector3_Order<int> r_missing{0, -1, 0};

        LocalizedMatrix hamiltonian;
        std::set<Vector3_Order<int>> legacy_support;
        for (int idx = 0; idx < 4; ++idx)
        {
            hamiltonian.emplace(r_present[idx], make_block(n, idx + 1));
            legacy_support.insert(r_present[idx]);
        }

        LocalizedAoOperators operators;
        operators.dimension = n;
        operators.overlap.emplace(r_present[1], make_block(n, 10));
        operators.overlap.emplace(r_missing, make_block(n, 11));
        std::set<Vector3_Order<int>> modern_support = legacy_support;
        modern_support.insert(r_missing);

        const auto temp_dir = []()
        {
            const auto parent = std::filesystem::temp_directory_path();
            for (int i = 0; i < 1000; ++i)
            {
                const auto path = parent / ("librpa_test_localized_io_257_" + std::to_string(i));
                if (std::filesystem::create_directory(path)) return path;
            }
            throw std::runtime_error("Cannot reserve a temporary directory for the CSR test");
        }();
        struct DirGuard
        {
            std::filesystem::path dir;
            ~DirGuard()
            {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        } guard{temp_dir};
        const auto legacy_path = temp_dir / "legacy_257.csr";
        const auto modern_path = temp_dir / "modern_257.csr";

        librpa::reader::write_headwing_hamiltonian_csr(legacy_path.string(), hamiltonian);
        const std::string legacy_actual = read_bytes(legacy_path);
        const std::string legacy_expected =
            format_serial_reference(hamiltonian, legacy_support, n, librpa_int::HA2EV, 0, 17, false);
        require(legacy_actual == legacy_expected, "257-dim legacy CSR output mismatch");

        librpa::reader::write_qsgw_hamiltonian_csr(modern_path.string(), hamiltonian, operators, 3,
                                                   2, 2);
        const std::string modern_actual = read_bytes(modern_path);
        const std::string modern_expected =
            format_serial_reference(hamiltonian, modern_support, n, 2.0, 3, 16, true, 2, 2);
        require(modern_actual == modern_expected, "257-dim modern CSR output mismatch");
        require(modern_actual.find(" # CSR values\n") != std::string::npos,
                "Missing modern CSR values marker");
        require(modern_actual.find(" # CSR column indices\n") != std::string::npos,
                "Missing modern CSR column indices marker");
        require(modern_actual.find(" # CSR row pointers\n") != std::string::npos,
                "Missing modern CSR row pointers marker");

        // Rejected legacy CSR inputs must validate before opening the file so an
        // existing destination is never truncated.
        {
            const auto existing_path = temp_dir / "preserve_existing.csr";
            const auto check_preserves_file = [&](const LocalizedMatrix& bad_blocks,
                                                  const char* case_name)
            {
                {
                    std::ofstream seed(existing_path, std::ios::binary | std::ios::trunc);
                    seed << "keep";
                }
                bool threw = false;
                try
                {
                    librpa::reader::write_headwing_hamiltonian_csr(existing_path.string(),
                                                                   bad_blocks);
                }
                catch (const std::runtime_error&)
                {
                    threw = true;
                }
                require(threw, case_name);
                require(read_bytes(existing_path) == "keep",
                        "Rejected legacy CSR write truncated existing file");
            };

            LocalizedMatrix empty_blocks;
            check_preserves_file(empty_blocks, "Empty legacy CSR blocks did not throw");

            LocalizedMatrix rect_blocks;
            rect_blocks.emplace(Vector3_Order<int>{0, 0, 0}, Matz(2, 1, MAJOR::ROW));
            check_preserves_file(rect_blocks, "Non-square legacy CSR block did not throw");

            LocalizedMatrix nan_blocks;
            Matz nan_mat = make_block(2, 1);
            nan_mat(0, 0) = cplxdb{std::numeric_limits<double>::quiet_NaN(), 0.0};
            nan_blocks.emplace(Vector3_Order<int>{0, 0, 0}, std::move(nan_mat));
            check_preserves_file(nan_blocks, "Non-finite legacy CSR block did not throw");
        }

        // Direct close-failure checks on the production writers: flush/write succeed,
        // and only close reports failure, so removing either production close check breaks the test.
        {
            LocalizedMatrix tiny;
            tiny.emplace(Vector3_Order<int>{0, 0, 0}, make_block(2, 1));
            std::ostringstream csr_stream;
            bool close_called = false;
            bool rejected_csr_close = false;
            try
            {
                librpa::reader::write_headwing_hamiltonian_csr_stream(
                    csr_stream,
                    [&]()
                    {
                        require(csr_stream.good(), "CSR stream already failed before close");
                        close_called = true;
                        csr_stream.setstate(std::ios::failbit);
                    },
                    "mock_legacy.csr", tiny);
            }
            catch (const std::runtime_error& e)
            {
                rejected_csr_close =
                    std::string(e.what()).find("Cannot close") != std::string::npos;
            }
            require(close_called && rejected_csr_close,
                    "Production legacy CSR stream writer did not detect close failure");
        }
        {
            const std::string header = "state_index,phase\n";
            const std::string row = "0,entering\n";
            const auto text_path = temp_dir / "qsgw_hartree.csv";
            librpa::reader::write_qsgw_text_output(text_path.string(), header.data(), header.size(),
                                                   false, "qsgw_hartree.csv");
            require(read_bytes(text_path) == header, "Text output file contents mismatch");

            std::ostringstream append_stream;
            bool close_called = false;
            bool rejected_text_close = false;
            try
            {
                librpa::reader::write_qsgw_text_output_stream(
                    append_stream,
                    [&]()
                    {
                        require(append_stream.good(), "Text stream already failed before close");
                        close_called = true;
                        append_stream.setstate(std::ios::failbit);
                    },
                    row.data(), row.size(), "qsgw_hartree.csv");
            }
            catch (const std::runtime_error& e)
            {
                rejected_text_close =
                    std::string(e.what()).find("Cannot write QSGW output") != std::string::npos;
            }
            require(close_called && rejected_text_close,
                    "Production text output stream writer did not detect close failure");
        }

        // On POSIX systems with /dev/full, small buffered writes fail on flush/close.
        if (std::filesystem::exists("/dev/full"))
        {
            LocalizedMatrix tiny;
            tiny.emplace(Vector3_Order<int>{0, 0, 0}, make_block(2, 1));
            bool rejected_csr = false;
            try
            {
                librpa::reader::write_headwing_hamiltonian_csr("/dev/full", tiny);
            }
            catch (const std::runtime_error&)
            {
                rejected_csr = true;
            }
            require(rejected_csr, "Legacy CSR write to /dev/full did not fail");

            const std::string small_append = "0,entering,grid,1,1,summary,0,0\n";
            bool rejected_text = false;
            try
            {
                librpa::reader::write_qsgw_text_output("/dev/full", small_append.data(),
                                                       small_append.size(), true,
                                                       "qsgw_hartree.csv");
            }
            catch (const std::runtime_error& e)
            {
                rejected_text =
                    std::string(e.what()).find("Cannot write QSGW output") != std::string::npos;
            }
            require(rejected_text, "Text output write to /dev/full did not fail");
        }

        std::cout << "test_localized_operator_io: 257-dim legacy/modern byte identity passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "test_localized_operator_io failed: " << e.what() << '\n';
        return 1;
    }
}
