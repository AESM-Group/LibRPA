#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../driver.h"
#include "../inputfile.h"
#include "../../src/utils/dev_options.h"
#include "../../src/utils/gw_options.h"

namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

void parse(const std::string &path, const std::string &settings,
           const char *task = "print_minimax")
{
    driver::driver_params = driver::DriverParams{};
    librpa_init_options(&driver::opts);
    librpa_int::global::dev_opts.use_mixed_type_ddla = false;
    {
        std::ofstream input(path);
        input << "task = " << task << "\nuse_gpu_replace_scalapack = false\n" << settings;
        require(bool(input), "failed to write backend input fixture");
    }
    parse_inputfile_to_params(path);
}

void check_selected(const char *linear, const char *eigen)
{
    require(std::strcmp(driver::opts.linear_algorithm, linear) == 0,
            "linear backend changed because of input whitespace/comments");
    require(std::strcmp(driver::opts.eigensolver_method, eigen) == 0,
            "eigensolver changed because of input whitespace/comments");
}
}

int main(int argc, char **argv)
{
    try
    {
        require(argc == 2, "backend input test requires a fixture path");
        const std::string path(argv[1]);
#ifdef LIBRPA_USE_DDLA
        const char *ddla = "ddla";
#else
        const char *ddla = "scalapack";
#endif
#ifdef LIBRPA_USE_ELPA
        const char *elpa = "elpa";
#else
        const char *elpa = "scalapack";
#endif
        for (const std::string suffix : {"\n", "   \t\n", " # CPU backend\n", " ! CPU backend\r\n"})
        {
            parse(path, "linear_algorithm = ddla" + suffix + "eigensolver_method = ddla" + suffix);
            check_selected(ddla, ddla);
            parse(path, "linear_algorithm = scalapack" + suffix + "eigensolver_method = elpa" + suffix);
            check_selected("scalapack", elpa);
        }
        parse(path, "linear_algorithm = invalid\nlinear_algorithm = ddla # last assignment\n"
                    "eigensolver_method = invalid\neigensolver_method = ddla ! last assignment");
        check_selected(ddla, ddla);
#ifdef LIBRPA_USE_DDLA
        parse(path, "linear_algorithm = ddla # CPU backend\neigensolver_method = ddla \t\n"
                    "use_mixed_type_ddla = true\n");
        check_selected("ddla", "ddla");
        require(librpa_int::global::dev_opts.use_mixed_type_ddla,
                "valid mixed DDLA input was not preserved");
#endif
        for (const std::string name : {"linear_algorithm", "eigensolver_method"})
            for (const std::string &value : std::vector<std::string>{"unknown", "dd la", "", "DDLA", std::string(300, 'x')})
            {
                bool rejected = false;
                try { parse(path, name + " = " + value + " # invalid selection\n"); }
                catch (const std::runtime_error &error)
                {
                    rejected = std::string(error.what()).find(name) != std::string::npos;
                }
                require(rejected, "invalid backend input must be rejected explicitly");
            }
        bool rejected = false;
        try { parse(path, "linear_algorithm = elpa\n"); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "ELPA is an eigensolver, not a dense linear backend");

        // Shared optical selection rules across G0W0, QSGW, and options 3/4/5/53.
        {
            const auto o3 = librpa_int::gw_optics(3);
            const auto o4 = librpa_int::gw_optics(4);
            const auto o5 = librpa_int::gw_optics(5);
            const auto o53 = librpa_int::gw_optics(53);
            require(o3.head && o3.wing && !o3.s_projection, "option 3 optical flags mismatch");
            require(o4.head && !o4.wing && !o4.s_projection, "option 4 optical flags mismatch");
            require(!o5.head && !o5.wing && !o5.s_projection, "option 5 must not be analytic");
            require(o53.head && o53.wing && o53.s_projection, "option 53 optical flags mismatch");

            LibrpaOptions o;
            librpa_init_options(&o);
            o.replace_w_head = LIBRPA_SWITCH_OFF;
            o.option_dielect_func = 53;
            o.use_2d_dielectric = LIBRPA_SWITCH_ON;
            require(!librpa_int::gw_optics(o).head && !librpa_int::gw_optics_error(o),
                    "replace_w_head=OFF must disable optical error checks");
            require(librpa_int::gw_optics_error(53, true) != nullptr,
                    "direct option 53 + 2D check must fail independent of replace_w_head");
            o.replace_w_head = LIBRPA_SWITCH_ON;
            require(librpa_int::gw_optics_error(o) != nullptr,
                    "option 53 with use_2d_dielectric=ON must fail");
            o.use_2d_dielectric = LIBRPA_SWITCH_OFF;
            require(librpa_int::qsgw_optics_error(o, "reference") != nullptr,
                    "QSGW option 53 with reference velocity must fail");
            require(librpa_int::qsgw_optics_error(o, "rotate_reference") == nullptr &&
                    librpa_int::qsgw_optics_error(o, "current_hr") == nullptr,
                    "QSGW option 53 with live velocity must succeed");
            o.option_dielect_func = 5;
            require(librpa_int::qsgw_optics_error(o, "current_hr") != nullptr,
                    "QSGW option 5 with replace_w_head=ON must fail");
        }
        const std::string live = "qsgw_update_hartree = false\nreplace_w_head = true\n"
                                 "option_dielect_func = 53\n";
        for (const auto *velocity : {"rotate_reference", "current_hr"})
        {
            parse(path, live + "qsgw_headwing_velocity = " + velocity + "\n", "qsgw");
            require(driver::opts.option_dielect_func == 53, "lost QSGW s-projected head");
        }
        parse(path, "qsgw_update_hartree = false\nreplace_w_head = true\n"
                    "option_dielect_func = 4\nqsgw_headwing_velocity = reference\n", "qsgw");
        require(driver::opts.option_dielect_func == 4, "lost QSGW head-only option 4");
        auto reject_optics = [&](const char *task, const std::string &settings, const char *reason)
        {
            try { parse(path, settings, task); }
            catch (const std::runtime_error &error)
            {
                require(std::string(error.what()).find(reason) != std::string::npos,
                        "unexpected optical validation message");
                return;
            }
            throw std::runtime_error("invalid optical configuration accepted");
        };
        reject_optics("qsgw", live + "qsgw_headwing_velocity = reference\n", "QSGW wings");
        reject_optics("qsgw", live + "qsgw_headwing_velocity = current_hr\nuse_2d_dielectric = true\n",
                      "requires use_2d_dielectric=false");
        reject_optics("qsgw", "qsgw_update_hartree = false\nreplace_w_head = true\n"
                              "option_dielect_func = 5\nqsgw_headwing_velocity = current_hr\n",
                      "QSGW requires an analytic head");
        reject_optics("qsgw", "qsgw_update_hartree = false\nread_sigc_mat_rf = true\n",
                      "read_sigc_mat_rf is unsupported");
        reject_optics("qsgw", "qsgw_update_hartree = false\nread_sigc = true\n",
                      "read_sigc_mat_rf is unsupported");
        reject_optics("g0w0", "replace_w_head = true\noption_dielect_func = 53\n"
                              "use_2d_dielectric = true\n",
                      "requires use_2d_dielectric=false");
        std::cout << "BACKEND_INPUT_TEST_PASS\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
