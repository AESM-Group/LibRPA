#pragma once

#include <algorithm>
#include <exception>
#include <sstream>
#include <string>
#include <vector>

namespace librpa_int::utils
{
// Only the calling thread touches the destination stream or driver callback.
// Buffer at most 256 formatted rows, regardless of the number of k or R points.
// Preserve row order and rethrow formatting errors outside the OpenMP region.
template <class Format, class Write>
void ordered_text_rows(int rows, int columns, const Format &format, const Write &write)
{
    constexpr int max_rows = 256;
    for (int start = 0; start < rows;)
    {
        const int n = std::min(rows - start, max_rows);
        std::vector<std::string> text(n);
        std::vector<std::exception_ptr> errors(n);
#pragma omp parallel for schedule(static) if (n > 1 && static_cast<long long>(n) * columns >= 4096)
        for (int index = 0; index < n; ++index)
        {
            try
            {
                std::ostringstream line;
                line.exceptions(std::ios::failbit | std::ios::badbit);
                format(line, start + index);
                text[index] = line.str();
            }
            catch (...) { errors[index] = std::current_exception(); }
        }
        for (int i = 0; i < n; ++i)
        {
            if (errors[i]) std::rethrow_exception(errors[i]);
            write(text[i]);
        }
        start += n;
    }
}
} // namespace librpa_int::utils
