#include "localized_operator_io.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../../src/utils/constants.h"
#include "../../src/utils/ordered_text.h"

namespace librpa::reader
{
namespace
{
using namespace librpa_int;

std::string line(std::istream& input)
{
    std::string result;
    while (std::getline(input, result))
    {
        const auto comment = result.find('#');
        if (comment != std::string::npos) result.erase(comment);
        if (result.find_first_not_of(" \t\r") != std::string::npos) return result;
    }
    throw std::runtime_error("Incomplete QSGW AO CSR input");
}

int last_integer(const std::string& text)
{
    std::istringstream input(text);
    std::string token;
    while (input >> token)
    {
    }
    std::size_t end = 0;
    const int value = std::stoi(token, &end);
    if (end != token.size()) throw std::runtime_error("Invalid QSGW AO CSR header");
    return value;
}

enum class CsrFormat
{
    Compact,
    Legacy,
    Modern,
};

std::tuple<int, int, CsrFormat> header(std::istream& input)
{
    std::string first = line(input);
    if (first.find("--- Ionic Step") != std::string::npos)
    {
        int n = -1, nr = -1;
        std::string text;
        while (std::getline(input, text))
        {
            if (text.find("--- Ionic Step") != std::string::npos)
                throw std::runtime_error("Multiple ionic steps in QSGW AO CSR input");
            if (text.find("number of localized basis") != std::string::npos)
            {
                if (!(std::istringstream(text) >> n))
                    throw std::runtime_error("Invalid QSGW AO CSR basis count");
            }
            if (text.find("number of Bravais lattice vector R") != std::string::npos)
            {
                if (!(std::istringstream(text) >> nr))
                    throw std::runtime_error("Invalid QSGW AO CSR R count");
            }
            if (text.find("CSR Format") != std::string::npos)
            {
                if (n <= 0 || nr < 0) throw std::runtime_error("Invalid QSGW AO CSR dimensions");
                return {n, nr, CsrFormat::Modern};
            }
        }
        throw std::runtime_error("Missing CSR Format section in QSGW AO input");
    }
    const bool native = first.find("STEP:") != std::string::npos ||
                        first.find("Matrix Dimension") != std::string::npos;
    if (first.find("STEP:") != std::string::npos) first = line(input);
    const int n = last_integer(first);
    const int nr = last_integer(line(input));
    if (n <= 0 || nr < 0) throw std::runtime_error("Invalid QSGW AO CSR dimensions");
    return {n, nr, native ? CsrFormat::Legacy : CsrFormat::Compact};
}

void skip_comment_lines(std::istream& input)
{
    input >> std::ws;
    while (input.peek() == '#')
    {
        std::string ignored;
        std::getline(input, ignored);
        input >> std::ws;
    }
}

// The number grammar below runs on two character sources: the stream buffer of
// a file, to find where its R blocks end, and the text of one block, to convert
// it. peek() returns EOF at the end.
struct StreamChars
{
    std::streambuf& buffer;
    int peek() { return buffer.sgetc(); }
    void next() { buffer.sbumpc(); }
};

// [p, end) must be followed by a NUL, which stops strtol and strtod.
struct TextChars
{
    const char *p, *end;
    int peek() const { return p < end ? static_cast<unsigned char>(*p) : EOF; }
    void next()
    {
        if (p < end) ++p;
    }
};

bool getline(TextChars& input, std::string& text)
{
    if (input.p == input.end) return false;
    const char* newline = std::find(input.p, input.end, '\n');
    text.assign(input.p, newline);
    input.p = newline == input.end ? newline : newline + 1;
    return true;
}

bool is_digit(const int c) { return c >= '0' && c <= '9'; }

template <class Chars>
void skip_space(Chars& input)
{
    for (int c = input.peek(); c == ' ' || (c >= '\t' && c <= '\r'); c = input.peek())
        input.next();
}

template <class Chars>
bool skip_int(Chars& input)
{
    skip_space(input);
    if (input.peek() == '+' || input.peek() == '-') input.next();
    if (!is_digit(input.peek())) return false;
    while (is_digit(input.peek())) input.next();
    return true;
}

// Passes the characters that libstdc++ stream extraction collects for a double
// in the C locale: a sign, digits with one decimal point, then one exponent
// marker after a mantissa digit, with its own sign. Returns false if there is no
// mantissa digit. Other tokens can also be invalid: read_real() checks them.
template <class Chars>
bool skip_real(Chars& input)
{
    skip_space(input);
    if (input.peek() == '+' || input.peek() == '-') input.next();
    bool mantissa = false, point = false;
    for (;; input.next())
    {
        const int c = input.peek();
        if (is_digit(c))
            mantissa = true;
        else if (c == '.' && !point)
            point = true;
        else
            break;
    }
    if (!mantissa) return false;
    if (input.peek() != 'e' && input.peek() != 'E') return true;
    input.next();
    if (input.peek() == '+' || input.peek() == '-') input.next();
    while (is_digit(input.peek())) input.next();
    return true;
}

// "re", "(re)" or "(re,im)", as operator>> for std::complex<double>.
// real(k) reads or skips part k and returns false to stop.
template <class Chars, class Real>
bool complex_parts(Chars& input, const Real& real)
{
    skip_space(input);
    if (input.peek() != '(') return real(0);
    input.next();
    if (!real(0)) return false;
    skip_space(input);
    int c = input.peek();
    input.next();
    if (c == ',')
    {
        if (!real(1)) return false;
        skip_space(input);
        c = input.peek();
        input.next();
    }
    return c == ')';
}

bool read_int(TextChars& input, int& value)
{
    skip_space(input);
    const char* begin = input.p;
    if (!skip_int(input)) return false;
    errno = 0;
    const long parsed = std::strtol(begin, nullptr, 10);
    if (errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX) return false;
    value = static_cast<int>(parsed);
    return true;
}

bool read_real(TextChars& input, double& value)
{
    skip_space(input);
    const char* begin = input.p;
    if (!skip_real(input)) return false;
    char* end = nullptr;
    errno = 0;
    value = std::strtod(begin, &end);
    if (end != input.p)
    {
        // strtod also takes forms outside the grammar, such as "0x1p3".
        const std::string token(begin, input.p);
        errno = 0;
        value = std::strtod(token.c_str(), &end);
        if (end != token.c_str() + token.size()) return false;
    }
    // Overflow is an error. Underflow is not. Compare with a finite number,
    // because -ffast-math can remove a test for infinity.
    return errno != ERANGE || std::abs(value) < 1.0;
}

template <class Input>
void csr_marker(Input& input, const std::string& expected)
{
    std::string text;
    while (getline(input, text))
    {
        const auto first = text.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        const auto last = text.find_last_not_of(" \t\r");
        if (text.substr(first, last - first + 1) != expected)
            throw std::runtime_error("Expected " + expected + " in QSGW AO CSR input");
        return;
    }
    throw std::runtime_error("Missing " + expected + " in QSGW AO CSR input");
}

// One R block of a CSR file: its header and the byte range of its body.
struct CsrBlock
{
    const std::string* file;
    int n, nnz;
    bool empty_has_pointers, upper_only;
    CsrFormat format;
    double scale;
    std::streamoff begin = 0, end = 0;
    Matz value{};

    bool has_body() const
    {
        return nnz != 0 || empty_has_pointers || format == CsrFormat::Modern;
    }
    void check_count() const
    {
        if (nnz < 0 || static_cast<long long>(nnz) > static_cast<long long>(n) * n)
            throw std::runtime_error("Invalid QSGW AO CSR nonzero count");
    }
};

// Converts one block. Only its own text is in memory, and only until the dense
// matrix is allocated.
Matz matrix(const CsrBlock& block)
{
    const int n = block.n, nnz = block.nnz;
    block.check_count();
    if (!block.has_body()) return Matz(n, n, MAJOR::ROW);  // zero-filled
    const bool modern = block.format == CsrFormat::Modern;
    std::vector<cplxdb> values(nnz);
    std::vector<int> columns(nnz), pointers(n + 1);
    {
        std::string text(static_cast<std::size_t>(block.end - block.begin), '\0');
        std::ifstream file(*block.file);
        if (!file.seekg(block.begin) || !file.read(&text[0], text.size()))
            throw std::runtime_error("Cannot read a QSGW AO CSR block from " + *block.file);
        TextChars input{text.data(), text.data() + text.size()};
        if (modern) csr_marker(input, "# CSR values");
        for (auto& x : values)
        {
            double part[2] = {0.0, 0.0};
            if (!complex_parts(input, [&](const int k) { return read_real(input, part[k]); }))
                throw std::runtime_error("Invalid QSGW AO CSR value");
            // The scale is positive, so the elements that are not stored stay zero.
            x = cplxdb(part[0], part[1]) * block.scale;
        }
        if (modern) csr_marker(input, "# CSR column indices");
        for (auto& x : columns)
            if (!read_int(input, x) || x < 0 || x >= n)
                throw std::runtime_error("Invalid QSGW AO CSR column");
        if (modern) csr_marker(input, "# CSR row pointers");
        for (auto& x : pointers)
            if (!read_int(input, x) || x < 0 || x > nnz)
                throw std::runtime_error("Invalid QSGW AO CSR row pointer");
        if (input.p != input.end)
            throw std::logic_error("The scan and the conversion of a QSGW AO CSR block differ");
    }
    if (pointers.front() != 0 || pointers.back() != nnz ||
        !std::is_sorted(pointers.begin(), pointers.end()))
        throw std::runtime_error("Invalid QSGW AO CSR row range");
    Matz result(n, n, MAJOR::ROW);  // zero-filled
    for (int row = 0; row < n; ++row)
    {
        int previous = -1;
        for (int j = pointers[row]; j < pointers[row + 1]; ++j)
        {
            if (columns[j] <= previous)
                throw std::runtime_error("QSGW AO CSR columns are not unique and ordered");
            previous = columns[j];
            if (!block.upper_only || columns[j] >= row) result(row, columns[j]) = values[j];
        }
    }
    return result;
}

// Moves the stream past a block body without converting it. Returns false
// where the text stops following the format.
bool skip_body(std::istream& input, const CsrBlock& block)
{
    try
    {
        block.check_count();
        if (!block.has_body()) return true;
        const bool modern = block.format == CsrFormat::Modern;
        StreamChars chars{*input.rdbuf()};
        const auto skip_part = [&](int) { return skip_real(chars); };
        if (modern) csr_marker(input, "# CSR values");
        for (int j = 0; j < block.nnz; ++j)
            if (!complex_parts(chars, skip_part)) return false;
        if (modern) csr_marker(input, "# CSR column indices");
        for (int j = 0; j < block.nnz; ++j)
            if (!skip_int(chars)) return false;
        if (modern) csr_marker(input, "# CSR row pointers");
        for (int j = 0; j <= block.n; ++j)
            if (!skip_int(chars)) return false;
        return true;
    }
    catch (const std::runtime_error&)
    {
        return false;
    }
}

// Records the block whose body starts at the stream position and moves past it.
void add_block(std::istream& input, std::vector<CsrBlock>& blocks, CsrBlock block)
{
    const auto offset = [&]
    {
        const std::streamoff position =
            input.rdbuf()->pubseekoff(0, std::ios::cur, std::ios::in);
        if (position < 0) throw std::runtime_error("Cannot seek in " + *block.file);
        return position;
    };
    block.begin = offset();
    const bool complete = skip_body(input, block);
    block.end = offset();
    blocks.push_back(std::move(block));
    // convert_blocks() finds the actual error in this block or an earlier one.
    if (!complete) throw std::logic_error("Unidentified error in a QSGW AO CSR block");
}

// Converts the blocks in parallel. Rethrows the first error in file order.
void convert_blocks(std::vector<CsrBlock>& blocks)
{
    std::exception_ptr error;
    std::atomic<std::size_t> first_error{blocks.size()};
#pragma omp parallel for schedule(monotonic : dynamic, 1)
    for (std::size_t i = 0; i < blocks.size(); ++i)
    {
        // Do not allocate more matrices when an earlier block is invalid.
        if (i > first_error) continue;
        try
        {
            blocks[i].value = matrix(blocks[i]);
        }
        catch (...)
        {
#pragma omp critical(csr_block_error)
            if (i < first_error)
            {
                first_error = i;
                error = std::current_exception();
            }
        }
    }
    if (error) std::rethrow_exception(error);
}

std::set<Vector3_Order<int>> csr_support(const librpa_int::LocalizedMatrix& blocks, const int n,
                                         const double scale)
{
    if (n <= 0 || n > std::numeric_limits<int>::max() / n)
        throw std::runtime_error("Invalid QSGW Hamiltonian CSR dimension");
    std::set<Vector3_Order<int>> support;
    for (const auto& [r, block] : blocks)
    {
        if (block.nr() != n || block.nc() != n)
            throw std::runtime_error("Invalid QSGW Hamiltonian CSR shape");
        for (std::size_t j = 0; j < block.size(); ++j)
        {
            const auto value = block.ptr()[j] * scale;
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                throw std::runtime_error("Non-finite QSGW Hamiltonian CSR value");
        }
        support.insert(r);
    }
    return support;
}

void write_full_hamiltonian_csr(std::ostream& output, const librpa_int::LocalizedMatrix& blocks,
                                const std::set<Vector3_Order<int>>& support, const int n,
                                const double scale, const int iteration, const int precision,
                                const bool modern = false, const int spin_directions = 1,
                                const int spin_index = 1)
{
    if (modern)
    {
        output << " --- Ionic Step " << iteration << " ---\n"
               << " # print H matrix in real space H(R)\n"
               << ' ' << spin_directions << " # number of spin directions\n " << spin_index
               << " # spin index\n " << n << " # number of localized basis\n " << support.size()
               << " # number of Bravais lattice vector R\n\n # CSR Format\n";
    }
    else
    {
        output << "STEP: " << iteration << "\nMatrix Dimension of H(R): " << n
               << "\nMatrix number of H(R): " << support.size() << '\n';
    }
    output << std::setprecision(precision) << std::scientific;
    const auto locale = output.getloc();
    // Every row in every cell has the same column indices. Cache one row.
    std::ostringstream index;
    index.imbue(locale);
    index.exceptions(std::ios::failbit | std::ios::badbit);
    for (int j = 0; j < n; ++j) index << j << ' ';
    const auto columns = index.str();
    index.str("");
    index << '\n';
    if (modern) index << " # CSR row pointers\n";
    for (int i = 0; i <= n; ++i) index << i * n << ' ';
    index << '\n';
    const auto pointers = index.str();
    for (const auto& r : support)
    {
        const auto found = blocks.find(r);
        // Explicit full CSR also represents all-zero padded blocks, avoiding
        // the consumers' different zero-nnz payload conventions.
        output << r.x << ' ' << r.y << ' ' << r.z << ' ' << n * n << '\n';
        if (modern) output << " # CSR values\n";
        librpa_int::utils::ordered_text_rows(n, n,
            [&](std::ostream& row, int i)
            {
                row.imbue(locale);
                row << std::setprecision(precision) << std::scientific;
                for (int j = 0; j < n; ++j)
                {
                    const auto z = found == blocks.end() ? cplxdb{} : found->second(i, j) * scale;
                    row << '(' << z.real() << ',' << z.imag() << ") ";
                }
            },
            [&](const std::string& row) { output << row; });
        output << '\n';
        if (modern) output << " # CSR column indices\n";
        for (int i = 0; i < n; ++i) output << columns;
        output << pointers;
    }
}
}  // namespace

librpa_int::LocalizedAoOperators read_headwing_ao_operators(const std::string& overlap_file,
                                                            const std::string& position_file,
                                                            const double position_scale_bohr)
{
    if (!(position_scale_bohr > 0.0) || !std::isfinite(position_scale_bohr))
        throw std::runtime_error("Invalid head/wing position-unit conversion");
    std::ifstream s(overlap_file), r(position_file);
    if (!s || !r) throw std::runtime_error("Cannot open QSGW head/wing S(R) or r(R) CSR input");
    const auto [n, ns, format_s] = header(s);
    const auto [nr, nr_blocks, format_r] = header(r);
    if (n != nr) throw std::runtime_error("QSGW head/wing S(R) and r(R) dimensions differ");
    // S(R) in file order, then r_x, r_y and r_z for each R.
    std::vector<CsrBlock> blocks;
    std::vector<Vector3_Order<int>> cells;
    try
    {
        std::set<Vector3_Order<int>> overlap_cells, position_cells;
        for (int i = 0; i < ns; ++i)
        {
            int x, y, z, nnz;
            skip_comment_lines(s);
            if (!(s >> x >> y >> z >> nnz))
                throw std::runtime_error("Incomplete QSGW overlap R block");
            add_block(s, blocks, {&overlap_file, n, nnz, false, true, format_s, 1.0});
            cells.emplace_back(x, y, z);
            if (!overlap_cells.insert(cells.back()).second)
                throw std::runtime_error("Duplicate QSGW overlap R block");
        }
        for (int i = 0; i < nr_blocks; ++i)
        {
            int x, y, z;
            skip_comment_lines(r);
            if (!(r >> x >> y >> z)) throw std::runtime_error("Incomplete QSGW position R block");
            for (int a = 0; a < 3; ++a)
            {
                int nnz;
                if (!(r >> nnz)) throw std::runtime_error("Incomplete QSGW position nonzero count");
                add_block(r, blocks,
                          {&position_file, n, nnz, format_r == CsrFormat::Compact, true, format_r,
                           position_scale_bohr});
                cells.emplace_back(x, y, z);
                if (a == 0 && !position_cells.insert(cells.back()).second)
                    throw std::runtime_error("Duplicate QSGW position R block");
            }
        }
        std::string trailing;
        skip_comment_lines(s);
        skip_comment_lines(r);
        if (s >> trailing || r >> trailing) throw std::runtime_error("Trailing QSGW AO CSR data");
    }
    catch (...)
    {
        // An error inside an earlier block comes first.
        convert_blocks(blocks);
        throw;
    }
    convert_blocks(blocks);
    librpa_int::LocalizedAoOperators result;
    result.dimension = n;
    const std::size_t n_overlap = ns;
    for (std::size_t i = 0; i < blocks.size(); ++i)
    {
        auto& target = i < n_overlap ? result.overlap : result.position[(i - n_overlap) % 3];
        target.emplace(cells[i], std::move(blocks[i].value));
    }
    return result;
}

librpa_int::LocalizedMatrix read_headwing_hamiltonian_csr(const std::string& filename,
                                                          const double energy_scale_ha)
{
    if (!(energy_scale_ha > 0.0) || !std::isfinite(energy_scale_ha))
        throw std::runtime_error("Invalid head/wing Hamiltonian-unit conversion");
    std::ifstream input(filename);
    if (!input) throw std::runtime_error("Cannot open head/wing H(R) CSR input: " + filename);
    const auto [n, nr, format] = header(input);
    std::vector<CsrBlock> blocks;
    std::vector<Vector3_Order<int>> cells;
    try
    {
        std::set<Vector3_Order<int>> unique_cells;
        for (int i = 0; i < nr; ++i)
        {
            int x, y, z, nnz;
            skip_comment_lines(input);
            if (!(input >> x >> y >> z >> nnz))
                throw std::runtime_error("Incomplete head/wing Hamiltonian R block");
            add_block(input, blocks, {&filename, n, nnz, false, false, format, energy_scale_ha});
            cells.emplace_back(x, y, z);
            if (!unique_cells.insert(cells.back()).second)
                throw std::runtime_error("Duplicate head/wing Hamiltonian R block");
        }
        std::string trailing;
        skip_comment_lines(input);
        if (input >> trailing)
            throw std::runtime_error("Trailing head/wing Hamiltonian CSR data");
    }
    catch (...)
    {
        // An error inside an earlier block comes first.
        convert_blocks(blocks);
        throw;
    }
    convert_blocks(blocks);
    librpa_int::LocalizedMatrix result;
    for (std::size_t i = 0; i < blocks.size(); ++i)
        result.emplace(cells[i], std::move(blocks[i].value));
    return result;
}
static std::pair<int, std::set<librpa_int::Vector3_Order<int>>> validate_headwing_hamiltonian_csr(
    const librpa_int::LocalizedMatrix& blocks)
{
    if (blocks.empty()) throw std::runtime_error("Empty QSGW head/wing Hamiltonian");
    const int n = blocks.begin()->second.nr();
    return {n, csr_support(blocks, n, librpa_int::HA2EV)};
}

static void write_validated_headwing_hamiltonian_csr_stream(
    std::ostream& output, const std::function<void()>& close_stream, const std::string& filename,
    const librpa_int::LocalizedMatrix& blocks, const int n,
    const std::set<librpa_int::Vector3_Order<int>>& support)
{
    if (!output) throw std::runtime_error("Cannot write QSGW head/wing Hamiltonian: " + filename);
    write_full_hamiltonian_csr(output, blocks, support, n, librpa_int::HA2EV, 0, 17);
    output.flush();
    if (!output) throw std::runtime_error("Cannot flush QSGW head/wing Hamiltonian: " + filename);
    close_stream();
    if (!output) throw std::runtime_error("Cannot close QSGW head/wing Hamiltonian: " + filename);
}

void write_headwing_hamiltonian_csr_stream(std::ostream& output,
                                           const std::function<void()>& close_stream,
                                           const std::string& filename,
                                           const librpa_int::LocalizedMatrix& blocks)
{
    const auto [n, support] = validate_headwing_hamiltonian_csr(blocks);
    write_validated_headwing_hamiltonian_csr_stream(output, close_stream, filename, blocks, n,
                                                    support);
}

void write_headwing_hamiltonian_csr(const std::string& filename,
                                    const librpa_int::LocalizedMatrix& blocks)
{
    const auto [n, support] = validate_headwing_hamiltonian_csr(blocks);
    std::ofstream output(filename);
    write_validated_headwing_hamiltonian_csr_stream(
        output, [&]() { output.close(); }, filename, blocks, n, support);
}

void write_qsgw_text_output_stream(std::ostream& output, const std::function<void()>& close_stream,
                                   const char* text, const std::size_t text_size,
                                   const std::string& label)
{
    if (!output) throw std::runtime_error("Cannot open QSGW output " + label);
    output.write(text, static_cast<std::streamsize>(text_size));
    close_stream();
    if (!output) throw std::runtime_error("Cannot write QSGW output " + label);
}

void write_qsgw_text_output(const std::string& path, const char* text, const std::size_t text_size,
                            const bool append, const std::string& label)
{
    std::ofstream file(path, append ? std::ios::app : std::ios::trunc);
    write_qsgw_text_output_stream(
        file, [&]() { file.close(); }, text, text_size, label);
}

void write_qsgw_hamiltonian_csr(const std::string& filename,
                                const librpa_int::LocalizedMatrix& blocks,
                                const librpa_int::LocalizedAoOperators& operators,
                                const int iteration, const int spin_directions,
                                const int spin_index)
{
    if (blocks.empty()) throw std::runtime_error("Empty QSGW Hamiltonian for export");
    if (iteration < 0) throw std::runtime_error("Invalid QSGW Hamiltonian export iteration");
    if ((spin_directions != 1 && spin_directions != 2) || spin_index < 1 ||
        spin_index > spin_directions)
        throw std::runtime_error("Invalid QSGW Hamiltonian export spin channel");
    const int n = blocks.begin()->second.nr();
    if (operators.dimension != n || operators.overlap.empty())
        throw std::runtime_error("QSGW Hamiltonian export AO operators differ from H(R)");
    auto support = csr_support(blocks, n, 2.0);
    const auto add_support = [&](const librpa_int::LocalizedMatrix& localized)
    {
        const auto extra = csr_support(localized, n, 1.0);
        support.insert(extra.begin(), extra.end());
    };
    add_support(operators.overlap);
    for (const auto& component : operators.position) add_support(component);

    const std::string temporary = filename + ".tmp";
    try
    {
        std::ofstream output(temporary);
        if (!output) throw std::runtime_error("Cannot write QSGW Hamiltonian: " + temporary);
        output.imbue(std::locale::classic());
        // Scientific precision 16 gives 17 significant decimal digits.
        write_full_hamiltonian_csr(output, blocks, support, n, 2.0, iteration, 16, true,
                                   spin_directions, spin_index);
        output.flush();
        if (!output) throw std::runtime_error("Cannot flush QSGW Hamiltonian: " + temporary);
        output.close();
        if (!output) throw std::runtime_error("Cannot close QSGW Hamiltonian: " + temporary);
        std::filesystem::rename(temporary, filename);
    }
    catch (...)
    {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}
}  // namespace librpa::reader
