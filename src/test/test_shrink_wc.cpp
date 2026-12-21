#include <cassert>
#include <complex>
#include <memory>
#include <type_traits>
#include <valarray>

#include "../core/shrink_wc.h"

using namespace librpa_int;

template <typename T>
void check_slice()
{
    ShrinkWcSlice<T> slice;
    const Vector3_Order<int> period{3, 1, 1};
    const Vector3_Order<int> plus{1, 0, 0};
    const Vector3_Order<int> minus{-1, 0, 0};
    ap_n_map<std::map<Vector3_Order<int>, Matz>> blocks;
    auto &cells = blocks[0][1];
    auto &a = cells[plus] = Matz(2, 3, MAJOR::ROW);
    auto &b = cells[minus] = Matz(2, 3, MAJOR::COL);
    a(1, 2) = {5, 7};
    b(1, 0) = {3, -2};

    auto first = slice.prepare(blocks, period);
    const auto &forward = first.at(0).at({1, {1, 0, 0}});
    const auto &reverse = first.at(1).at({0, {1, 0, 0}});
    assert(forward.shape[0] == 2 && forward.shape[1] == 3);
    assert(reverse.shape[0] == 3 && reverse.shape[1] == 2);
    if constexpr (std::is_same_v<T, double>)
    {
        assert(forward(1, 2) == 5);
        assert(reverse(0, 1) == 3);
    }
    else
    {
        assert(forward(1, 2) == cplxdb(5, 7));
        assert(reverse(0, 1) == cplxdb(3, 2));
    }

    // Keep a weak reference to distinguish reuse from a new allocation
    // at an address the allocator happens to have recycled.
    const std::weak_ptr<std::valarray<T>> storage = forward.data;
    const auto *values = forward.ptr();
    first.clear();
    a.zero_out();
    a(0, 1) = {8, 0};
    b.zero_out();
    b(1, 0) = {1e-16, 0};
    const auto second = slice.prepare(blocks, period);
    assert(second.size() == 1 && second.at(0).size() == 1);
    const auto &updated = second.at(0).at({1, {1, 0, 0}});
    assert(storage.lock() == updated.data && updated.ptr() == values);
    assert(updated(0, 1) == T(8) && updated(1, 2) == T(0));
    assert(slice.prepare({}, period).empty());
}

int main()
{
    check_slice<double>();
    check_slice<cplxdb>();
}
