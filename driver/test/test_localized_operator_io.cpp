// The native AO operator CSR reader must return the exact value of each stored
// element in the three supported layouts. For an invalid file it must report
// the first error in file order.
#include <omp.h>

#include <array>
#include <atomic>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "../reader/localized_operator_io.h"

// Total size of the requests to operator new, for test_stop_after_error().
std::atomic<std::size_t> allocated_bytes{0};

void *operator new(const std::size_t size)
{
    allocated_bytes += size;
    if (void *p = std::malloc(size == 0 ? 1 : size)) return p;
    throw std::bad_alloc();
}
// Not inline: GCC would report free() as a mismatch for operator new.
[[gnu::noinline]] void operator delete(void *p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void *p, std::size_t) noexcept { std::free(p); }

namespace
{
using Z = std::complex<double>;
using Cell = librpa_int::Vector3_Order<int>;
namespace fs = std::filesystem;
namespace reader = librpa::reader;
constexpr int n = 3;

enum class Layout
{
    compact,
    legacy,
    modern
};

struct Token
{
    std::string text;
    Z value;
};

// The expected values are literals. Stream extraction of some of these tokens,
// such as subnormal numbers, depends on the C++ library.
const std::vector<Token> tokens{{"1.0660465743997932e-05", 1.0660465743997932e-05},
                                {"-2.2253566182485781e-05", -2.2253566182485781e-05},
                                {"3", 3.0},
                                {"+4.5E+2", 450.0},
                                {".5", 0.5},
                                {"-0.", -0.0},
                                {"(1.25e-3,-7.5e-1)", {1.25e-3, -7.5e-1}},
                                {"( 1.5 , -2.5 )", {1.5, -2.5}},
                                {"(2.5)", 2.5},
                                {"4.9e-324", 4.9e-324},
                                {"1e-400", 0.0},
                                {"7.000000000000001", 7.000000000000001}};

struct Block
{
    std::vector<Token> values;
    std::vector<int> columns, pointers;
};

Block make_block(const int shift, const bool empty = false)
{
    Block b;
    for (int row = 0; row < n; ++row)
    {
        b.pointers.push_back(static_cast<int>(b.columns.size()));
        for (int col = 0; col < n; ++col)
            if (!empty && (row + col + shift) % 3 != 1)
            {
                b.columns.push_back(col);
                b.values.push_back(tokens[(b.values.size() + 2 * shift) % tokens.size()]);
            }
    }
    b.pointers.push_back(static_cast<int>(b.columns.size()));
    return b;
}

void write(const fs::path &path, const std::function<void(std::ostream &)> &body)
{
    std::ofstream out(path);
    body(out);
}

void write_header(std::ostream &out, const Layout layout, const int size, const std::size_t cells)
{
    if (layout == Layout::modern)
        out << " --- Ionic Step 1 ---\n # print matrix in real space\n"
            << " 1 # number of spin directions\n 1 # spin index\n " << size
            << " # number of localized basis\n " << cells
            << " # number of Bravais lattice vector R\n"
            << "\n user_defined_lattice\n 1\n 15 0 0\n\n # CSR Format\n";
    else if (layout == Layout::legacy)
        out << "STEP: 0\nMatrix Dimension of H(R): " << size << "\nMatrix number of H(R): " << cells
            << '\n';
    else
        out << size << '\n' << cells << '\n';
}

// An empty block has a body in the modern layout, and in the compact layout of r(R).
void write_body(std::ostream &out, const Block &b, const Layout layout, const bool position)
{
    const bool modern = layout == Layout::modern;
    if (b.values.empty() && !modern && !(position && layout == Layout::compact)) return;
    if (modern) out << " # CSR values\n";
    for (const auto &v : b.values) out << ' ' << v.text;
    out << '\n';
    if (modern) out << " # CSR column indices\n";
    for (const int c : b.columns) out << ' ' << c;
    out << '\n';
    if (modern) out << " # CSR row pointers\n";
    for (const int p : b.pointers) out << ' ' << p;
    out << '\n';
}

// Compares values, not bit patterns. Fast floating-point models, the default of
// the Intel compiler, do not keep the sign of zero or subnormal numbers.
void check(const librpa_int::Matz &m, const Block &b, const bool upper_only, const double scale,
           const std::string &what)
{
    std::array<Z, n * n> expected{};
    for (int row = 0; row < n; ++row)
        for (int j = b.pointers[row]; j < b.pointers[row + 1]; ++j)
            if (!upper_only || b.columns[j] >= row)
                expected[row * n + b.columns[j]] = b.values[j].value * scale;
    for (int row = 0; row < n; ++row)
        for (int col = 0; col < n; ++col)
            if (m(row, col) != expected[row * n + col])
                throw std::runtime_error(what + " differs at (" + std::to_string(row) + "," +
                                         std::to_string(col) + ")");
}

void test_layout(const fs::path &dir, const Layout layout)
{
    const std::vector<Cell> cells{{0, 0, 0}, {-1, 0, 2}, {1, 0, 0}, {0, -1, 0}, {2, 1, -1}};
    const int nc = static_cast<int>(cells.size());
    const auto s = (dir / "s.csr").string(), r = (dir / "r.csr").string(),
               h = (dir / "h.csr").string();
    const auto block = [](const int c, const int shift) { return make_block(c + shift, c == 2); };
    const auto cell = [&](std::ostream &out, const int c) -> std::ostream &
    {
        if (layout == Layout::modern) out << "# block comment\n";
        return out << cells[c].x << ' ' << cells[c].y << ' ' << cells[c].z;
    };
    for (const auto &[path, shift] : {std::pair<std::string, int>{s, 0}, {h, 3}})
        write(path, [&, shift = shift](std::ostream &out)
              {
                  write_header(out, layout, n, cells.size());
                  for (int c = 0; c < nc; ++c)
                  {
                      const auto b = block(c, shift);
                      cell(out, c) << ' ' << b.values.size() << '\n';
                      write_body(out, b, layout, false);
                  }
              });
    write(r, [&](std::ostream &out)
          {
              write_header(out, layout, n, cells.size());
              for (int c = 0; c < nc; ++c)
              {
                  cell(out, c) << '\n';
                  for (int a = 0; a < 3; ++a)
                  {
                      const auto b = block(c, 5 + a);
                      out << b.values.size() << '\n';
                      write_body(out, b, layout, true);
                  }
              }
              if (layout == Layout::modern) out << "# closing comment\n";
          });
    const double length = 1.8897261246257702, energy = 0.5;
    const auto ops = reader::read_headwing_ao_operators(s, r, length);
    const auto hamiltonian = reader::read_headwing_hamiltonian_csr(h, energy);
    if (ops.dimension != n || ops.overlap.size() != cells.size() ||
        hamiltonian.size() != cells.size())
        throw std::runtime_error("block counts differ");
    for (int c = 0; c < nc; ++c)
    {
        check(ops.overlap.at(cells[c]), block(c, 0), true, 1.0, "S");
        check(hamiltonian.at(cells[c]), block(c, 3), false, energy, "H");
        for (int a = 0; a < 3; ++a)
            check(ops.position[a].at(cells[c]), block(c, 5 + a), true, length, "r");
    }
}

void expect_error(const std::string &message, const std::function<void()> &read)
{
    std::string error = "no error";
    try
    {
        read();
    }
    catch (const std::exception &e)
    {
        error = e.what();
    }
    if (error.find(message) == std::string::npos)
        throw std::runtime_error("expected \"" + message + "\", got \"" + error + "\"");
}

// Full text of the values, the columns and the row pointers of a 2 x 2 block
// with two elements, at the lattice vector (x, 0, 0).
struct RawBlock
{
    int x;
    std::string body;
};

const std::string good = "1.0 2.0\n0 1\n0 1 2\n";

std::string bad_values(const std::string &value) { return value + " 2.0\n0 1\n0 1 2\n"; }

void test_hamiltonian_errors(const fs::path &dir)
{
    const auto path = (dir / "bad_h.csr").string();
    const auto expect = [&](const std::string &message, const std::vector<RawBlock> &blocks,
                            const std::string &trailing = "")
    {
        write(path, [&](std::ostream &out)
              {
                  write_header(out, Layout::legacy, 2, blocks.size());
                  for (const auto &b : blocks) out << b.x << " 0 0 2\n" << b.body;
                  out << trailing;
              });
        expect_error(message, [&] { reader::read_headwing_hamiltonian_csr(path, 1.0); });
    };
    const std::string value = "Invalid QSGW AO CSR value", column = "Invalid QSGW AO CSR column",
                      pointer = "Invalid QSGW AO CSR row pointer",
                      range = "Invalid QSGW AO CSR row range";
    // Tokens without a finite value fail as a value.
    for (const std::string bad : {"nan", "inf", "1e999", "-1e999", "(1.0,1e999)", "-.", "1e",
                                  "1.5e+", "+.e1", "(1.0,2.0", "( 1.0 , 2.0 x", "(1.0 2.0)"})
        expect(value, {{0, bad_values(bad)}});
    for (const std::string bad : {"1e", "2.0e-"})
        expect(value, {{0, "1.0 " + bad + "\n0 1\n0 1 2\n"}});
    // After a valid prefix, the rest of the token fails in the next field.
    for (const std::string bad : {"1.0x", "0x1p3"}) expect(value, {{0, bad_values(bad)}});
    expect(column, {{0, "1.0 2.0x\n0 1\n0 1 2\n"}});
    for (const std::string bad : {"2", "-1", "x", "4294967296", "99999999999999999999"})
        expect(column, {{0, "1.0 2.0\n0 " + bad + "\n0 1 2\n"}});
    for (const std::string bad : {"3", "-1", "x"})
        expect(pointer, {{0, "1.0 2.0\n0 1\n0 " + bad + " 2\n"}});
    expect(pointer, {{0, "1.0 2.0\n0 1.5\n0 1 2\n"}});
    for (const std::string bad : {"1 1 2", "0 1 1", "0 2 1"})
        expect(range, {{0, "1.0 2.0\n0 1\n" + bad + "\n"}});
    for (const std::string bad : {"1 0\n0 2 2", "1 1\n0 2 2"})
        expect("columns are not unique and ordered", {{0, "1.0 2.0\n" + bad + "\n"}});
    expect(pointer, {{0, "1.0 2.0\n0 1\n0 1"}});
    write(path, [&](std::ostream &out)
          {
              write_header(out, Layout::legacy, 3, 1);
              out << "0 0 0 2\n1.0 2.0\n0 1\n0 2 1 2\n";
          });
    expect_error(range, [&] { reader::read_headwing_hamiltonian_csr(path, 1.0); });
    // "0x1p3" is the value 0, and then text that is not the next marker.
    write(path, [&](std::ostream &out)
          {
              write_header(out, Layout::modern, 2, 1);
              out << "0 0 0 1\n # CSR values\n0x1p3\n # CSR column indices\n0\n"
                  << " # CSR row pointers\n0 1 1\n";
          });
    expect_error("Expected # CSR column indices",
                 [&] { reader::read_headwing_hamiltonian_csr(path, 1.0); });
    // The first error in file order. "1e999" is found when the block is
    // converted, and "nan" already when the file is scanned.
    const std::string late = bad_values("1e999"), early = bad_values("nan");
    const std::string bad_column = "1.0 2.0\n0 9\n0 1 2\n";
    expect(value, {{0, late}, {1, bad_column}});
    expect(column, {{0, bad_column}, {1, late}});
    expect(column, {{0, bad_column}, {1, early}});
    expect(value, {{0, late}, {0, good}});
    expect(value, {{0, good}, {0, late}});
    expect(value, {{0, late}, {1, good}}, "junk\n");
    expect("Duplicate head/wing Hamiltonian", {{0, good}, {1, good}, {1, good}});
    expect("Duplicate head/wing Hamiltonian", {{0, good}, {0, good}, {1, late}});
    expect("Trailing head/wing Hamiltonian", {{0, good}, {1, good}}, "junk\n");
}

// With two threads, the error of the first block must win both when it is found
// before the error of the second block and when it is found after it.
void test_error_order_between_threads(const fs::path &dir)
{
    constexpr int size = 256;
    const auto path = (dir / "order.csr").string();
    const auto quick = [](std::ostream &out, const int x)
    {
        out << x << " 0 0 1\n1e999\n0\n0";
        for (int row = 0; row < size; ++row) out << " 1";
        out << '\n';
    };
    // A full block, where only the last row pointer is wrong.
    const auto slow = [](std::ostream &out, const int x)
    {
        out << x << " 0 0 " << size * size << '\n';
        for (int j = 0; j < size * size; ++j) out << "1.5 ";
        for (int j = 0; j < size * size; ++j) out << j % size << ' ';
        for (int row = 0; row < size; ++row) out << row * size << ' ';
        out << "0\n";
    };
    for (const bool quick_first : {true, false})
    {
        write(path, [&](std::ostream &out)
              {
                  write_header(out, Layout::legacy, size, 2);
                  quick_first ? quick(out, 0) : slow(out, 0);
                  quick_first ? slow(out, 1) : quick(out, 1);
              });
        expect_error(quick_first ? "Invalid QSGW AO CSR value" : "Invalid QSGW AO CSR row range",
                     [&] { reader::read_headwing_hamiltonian_csr(path, 1.0); });
    }
}

// The blocks after an invalid block must not allocate their dense matrices.
// One thread, because other threads can start later blocks before the error.
void test_stop_after_error(const fs::path &dir)
{
    constexpr int size = 256, cells = 8;
    const auto path = (dir / "stop.csr").string();
    write(path, [&](std::ostream &out)
          {
              write_header(out, Layout::legacy, size, cells);
              out << "0 0 0 1\n1e999\n0\n0";
              for (int row = 0; row < size; ++row) out << " 1";
              for (int x = 1; x < cells; ++x) out << '\n' << x << " 0 0 0";
              out << '\n';
          });
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const std::size_t before = allocated_bytes;
    expect_error("Invalid QSGW AO CSR value",
                 [&] { reader::read_headwing_hamiltonian_csr(path, 1.0); });
    const std::size_t bytes = allocated_bytes - before;
    omp_set_num_threads(threads);
    if (bytes >= sizeof(Z) * size * size)
        throw std::runtime_error("the reader allocates matrices after an invalid block");
}

void test_operator_errors(const fs::path &dir)
{
    const auto s_path = (dir / "bad_s.csr").string(), r_path = (dir / "bad_r.csr").string();
    // Each r(R) block uses one body for its three components.
    const auto expect = [&](const std::string &message, const std::vector<RawBlock> &s,
                            const std::vector<RawBlock> &r, const std::string &s_end = "",
                            const std::string &r_end = "")
    {
        write(s_path, [&](std::ostream &out)
              {
                  write_header(out, Layout::compact, 2, s.size());
                  for (const auto &b : s) out << b.x << " 0 0 2\n" << b.body;
                  out << s_end;
              });
        write(r_path, [&](std::ostream &out)
              {
                  write_header(out, Layout::compact, 2, r.size());
                  for (const auto &b : r)
                  {
                      out << b.x << " 0 0\n";
                      for (int a = 0; a < 3; ++a) out << "2\n" << b.body;
                  }
                  out << r_end;
              });
        expect_error(message, [&] { reader::read_headwing_ao_operators(s_path, r_path, 1.0); });
    };
    const std::string value = "Invalid QSGW AO CSR value", column = "Invalid QSGW AO CSR column",
                      trailing = "Trailing QSGW AO CSR data";
    const std::string late = bad_values("1e999"), bad_column = "1.0 2.0\n0 9\n0 1 2\n";
    expect("no error", {{0, good}}, {{0, good}}, "# comment\n", "# comment\n");
    expect("Duplicate QSGW overlap", {{0, good}, {0, good}}, {{0, late}});
    expect("Duplicate QSGW position", {{0, good}}, {{1, good}, {1, good}});
    expect(trailing, {{0, good}}, {{0, good}}, "junk\n");
    expect(trailing, {{0, good}}, {{0, good}}, "", "junk\n");
    // S(R) comes before r(R), and both come before the trailing text.
    expect(value, {{0, late}}, {{0, bad_column}}, "junk\n");
    expect(column, {{0, bad_column}}, {{0, late}});
    expect(value, {{0, good}}, {{0, late}, {0, good}});
    expect(value, {{0, good}}, {{0, late}}, "", "junk\n");
}
}  // namespace

int main()
{
    const auto dir = fs::temp_directory_path() /
                     ("librpa_csr_io_" + std::to_string(std::random_device{}()));
    std::error_code create_error;
    if (!fs::create_directory(dir, create_error))
    {
        std::cerr << "Cannot create test directory " << dir << std::endl;
        return 1;
    }
    int status = 0;
    try
    {
        for (const auto layout : {Layout::compact, Layout::legacy, Layout::modern})
            test_layout(dir, layout);
        test_hamiltonian_errors(dir);
        test_error_order_between_threads(dir);
        test_stop_after_error(dir);
        test_operator_errors(dir);
        std::cout << "LOCALIZED_OPERATOR_IO_OK" << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        status = 1;
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    return status;
}
