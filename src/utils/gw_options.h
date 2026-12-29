#pragma once

#include <string_view>

#include "librpa_options.h"

namespace librpa_int
{
// Describe the numerical prescription independently of the velocity source.
// External dielectric data (including option 5) never request an analytic wing.
struct GWOptics
{
    bool head;
    bool wing;
    bool s_projection;
};

constexpr GWOptics gw_optics(int option)
{
    switch (option)
    {
        case 3: return {true, true, false};
        case 4: return {true, false, false};
        case 53: return {true, true, true};
        default: return {false, false, false};
    }
}

inline GWOptics gw_optics(const LibrpaOptions& opts)
{
    return opts.replace_w_head == LIBRPA_SWITCH_ON ? gw_optics(opts.option_dielect_func)
                                                   : GWOptics{};
}

inline const char* gw_optics_error(int option, LibrpaSwitch use_2d_dielectric)
{
    if (gw_optics(option).s_projection && use_2d_dielectric == LIBRPA_SWITCH_ON)
        return "option_dielect_func=53 requires use_2d_dielectric=false";
    return nullptr;
}

inline const char* gw_optics_error(const LibrpaOptions& opts)
{
    return opts.replace_w_head == LIBRPA_SWITCH_ON
               ? gw_optics_error(opts.option_dielect_func, opts.use_2d_dielectric)
               : nullptr;
}

inline const char* qsgw_optics_error(const LibrpaOptions& opts, std::string_view velocity)
{
    const auto optical = gw_optics(opts);
    if (opts.replace_w_head == LIBRPA_SWITCH_ON && !optical.head)
        return "QSGW requires an analytic head when replace_w_head is enabled";
    if (optical.wing && velocity == "reference")
        return "QSGW wings require rotate_reference or current_hr velocity";
    return gw_optics_error(opts);
}
}  // namespace librpa_int
