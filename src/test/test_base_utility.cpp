#include "../utils/base_utility.h"
#include "../utils/ordered_text.h"
#include <cassert>
#include <stdexcept>

using namespace librpa_int;

int main (int argc, char *argv[])
{

    assert(!is_complex<double>());
    assert(is_complex<std::complex<float>>());

    bool b;
    b = std::is_same<double, to_real<std::complex<double>>::type>::value;
    assert(b);

    // lexico comparison for pair
    auto row_fast = FastLess<std::pair<int, int>>{true}; // row index runs faster
    assert(row_fast({1, 0}, {0, 1}));
    auto col_fast = FastLess<std::pair<int, int>>{false};
    assert(col_fast({0, 1}, {1, 0}));

    // Cross chunk boundaries. The callback must see each row once and in order.
    int next = 0;
    utils::ordered_text_rows(521, 512, [](auto &line, int i) { line << i; },
        [&](const auto &row) {
            if (row != std::to_string(next++)) throw std::runtime_error("out-of-order export");
        });
    if (next != 521) return 1;
    bool failed = false;
    try
    {
        utils::ordered_text_rows(96, 128,
            [](auto &, int i) { if (i == 37) throw std::runtime_error("bad row"); },
            [](const auto &) {});
    }
    catch (const std::runtime_error &e) { failed = std::string(e.what()) == "bad row"; }
    if (!failed) return 1;

    // Empty matrices do not emit any data. A failing sink stops at that row.
    int writes = 0;
    const auto write = [&](const std::string&) {
        if (++writes == 3) throw std::runtime_error("bad sink");
    };
    utils::ordered_text_rows(0, 1, [](auto&, int) {}, write);
    if (writes != 0) return 1;
    try
    {
        utils::ordered_text_rows(8, 512, [](auto& line, int i) { line << i; }, write);
        return 1;
    }
    catch (const std::runtime_error& e)
    {
        if (std::string(e.what()) != "bad sink" || writes != 3) return 1;
    }

    return 0;
}
