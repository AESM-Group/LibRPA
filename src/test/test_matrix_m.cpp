#include <array>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "../math/matrix_m.h"
#include "testutils.h"

using namespace std;
using namespace librpa_int;

static void test_constuctor()
{
    Matd m1(2, 3, MAJOR::COL);
    m1.zero_out();
    m1(0, 1) = 1.0;
    m1(1, 0) = 2.0;
    printf("Matrix (set column-major)\n%s", str(m1).c_str());
    auto det = get_determinant(m1);
    printf("Determinant = %f\n", det);
    assert(fequal(det, -2.0));

    m1.swap_to_row_major();
    printf("Matrix (swap to row-major)\n%s", str(m1).c_str());
    det = get_determinant(m1);
    printf("Determinant = %f\n", det);
    assert(fequal(det, -2.0));
}

static void test_minmax()
{
    int ir = 0, ic = 0;
    Matd m1({{1.0, 2.0}, {3.0, -4.0}}, MAJOR::ROW);
    assert(fequal(m1.max(), 3.0));
    assert(fequal(m1.min(), -4.0));
    m1.argmin(ir, ic);
    assert( ir == 1 && ic == 1);
    m1.argmax(ir, ic);
    assert( ir == 1 && ic == 0);

    // complex matrix
    Matz mc1({{1.0, 2.0}, {3.0, -4.0}}, MAJOR::ROW);
    assert(fequal(mc1.max(), 4.0));
    assert(fequal(mc1.min(), 1.0));
    mc1.argmin(ir, ic);
    assert( ir == 0 && ic == 0);
    mc1.argmax(ir, ic);
    assert( ir == 1 && ic == 1);
}

static void test_power_hemat()
{
    cout << "Run test_power_hemat" << endl;
    const int n = 8;
    auto hemat = random_he_selected_ev<double>(n, {1.0, 2.25, 4.0, 9.0}, MAJOR::ROW);
    cout << "hemat" << endl << hemat;
    const auto hemat_back = hemat.copy();
    auto sqrt_hemat = power_hemat(hemat, 0.5, false, false);
    cout << "hemat after power_hemat" << endl << hemat;
    assert(hemat == hemat_back);
    assert(hemat == sqrt_hemat * sqrt_hemat);
    hemat.swap_to_col_major();
    sqrt_hemat = power_hemat(hemat, 0.5, false, false);
    assert(hemat == sqrt_hemat * sqrt_hemat);
}

static void test_multiply()
{
    Matd m1({{1.0, 2.0}, {2.0, -1.0}}, MAJOR::ROW);
    Matd m2({{2.0, 0.0, -1.0}, {1.0, -1.0, 0.0}}, MAJOR::ROW);
    printf("Mat1\n%sMat2\n%s", str(m1).c_str(), str(m2).c_str());
    auto m1_times_m2 = m1 * m2;
    printf("Mat1*Mat2\n%s", str(m1_times_m2).c_str());
    Matd m3({{4.0, -2.0, -1.0}, {3.0, 1.0, -2.0}}, MAJOR::ROW);
    assert(fequal_array(6, m1_times_m2.ptr(), m3.ptr()));

    // same result should be obtained with column-major
    m1.swap_to_col_major();
    m2.swap_to_col_major();
    m1_times_m2 = m1 * m2;
    m3.swap_to_col_major();
    assert(fequal_array(6, m1_times_m2.ptr(), m3.ptr()));
}

static void test_conjugate()
{
    Matz m({{{1.0, -2.0}, {2.0, -1.0}}, {{2.0, 1.0}, -1.0}});
    Matz m_conj_ref({{{1.0, 2.0}, {2.0, 1.0}}, {{2.0, -1.0}, -1.0}});
    m.conj();
    assert(m == m_conj_ref);
}

static void test_real_matrix_with_complex_market_encoding()
{
    const Matd matrix({{0.25, -2.0}, {0.0, 4.0}}, MAJOR::ROW);
    std::stringstream output;
    print_matrix_mm(matrix, output, "", 0.5, true, true);

    std::string line;
    std::getline(output, line);
    assert(line == "%%MatrixMarket matrix coordinate complex general");
    std::getline(output, line);
    assert(line == "%");
    int rows = 0, cols = 0, nnz = 0;
    output >> rows >> cols >> nnz;
    assert(output && rows == 2 && cols == 2 && nnz == 2);
    for (int i = 0; i < nnz; ++i)
    {
        int row = 0, col = 0;
        double real = 0.0, imag = 1.0;
        output >> row >> col >> real >> imag;
        assert(output && row == i + 1 && col == 2 && real == matrix(i, 1) && imag == 0.0);
    }
    assert((output >> std::ws).eof());
}

static void test_real_matrix_with_complex_csc_encoding(MAJOR major)
{
    constexpr int n = 17;
    constexpr int nnz = n * (n - 1) - 1; // More than one batch of 256 entries.
    Matd matrix(n, n, major);
    matrix.zero_out();
    for (int col = 1; col < n; ++col)
        for (int row = 0; row < n; ++row)
            matrix(row, col) = -100.0 * (col + 1) - row;
    matrix(5, 1) = 0.25;

    const char *filename = "test_matrix_m_complex_encoding.csc";
    write_matrix_elsi_csc(matrix, filename, 0.5, true);
    std::ifstream input(filename, std::ios::binary);
    std::array<int64_t, 16> header{};
    std::array<int64_t, n> column_starts{};
    std::array<int32_t, nnz> rows{};
    std::array<double, 2 * nnz> values{};
    input.read(reinterpret_cast<char *>(header.data()), sizeof(header));
    input.read(reinterpret_cast<char *>(column_starts.data()), sizeof(column_starts));
    input.read(reinterpret_cast<char *>(rows.data()), sizeof(rows));
    input.read(reinterpret_cast<char *>(values.data()), sizeof(values));
    assert(input && input.peek() == std::char_traits<char>::eof());
    input.close();
    const int remove_result = std::remove(filename);
    assert(remove_result == 0);

    constexpr int64_t unset = -910910;
    const std::array<int64_t, 16> expected_header{
        170915, unset, 1, n, 0, nnz, unset, unset,
        unset, unset, unset, unset, unset, unset, unset, unset};
    assert(header == expected_header);
    assert(column_starts[0] == 1);
    int i = 0;
    for (int col = 1; col < n; ++col)
    {
        assert(column_starts[col] == i + 1);
        for (int row = 0; row < n; ++row)
        {
            if (col == 1 && row == 5)
                continue;
            assert(i < nnz);
            assert(rows[i] == row + 1);
            assert(values[2 * i] == matrix(row, col) && values[2 * i + 1] == 0.0);
            ++i;
        }
    }
    assert(i == nnz);
}

int main (int argc, char *argv[])
{
    test_constuctor();
    test_multiply();
    test_minmax();
    test_power_hemat();
    test_conjugate();
    test_real_matrix_with_complex_market_encoding();
    test_real_matrix_with_complex_csc_encoding(MAJOR::COL);
    test_real_matrix_with_complex_csc_encoding(MAJOR::ROW);
    return 0;
}
