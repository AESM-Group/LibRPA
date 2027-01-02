#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../driver.h"
#include "../inputfile.h"
#include "../../src/utils/dev_options.h"

namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

void parse(const std::string &path, const std::string &settings, bool set_cpu_default = true)
{
    driver::driver_params = driver::DriverParams{};
    librpa_init_options(&driver::opts);
    librpa_int::global::dev_opts = librpa_int::DevOptions{};
    {
        std::ofstream input(path);
        input << "task = print_minimax\nuse_gpu_replace_scalapack = false\n" << settings;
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
        // Development options are input-file parameters, not environment variables.
        parse(path, "");
        const auto &dev = librpa_int::global::dev_opts;
        require(!dev.direct_chi0_bandpair_diag && !dev.direct_chi0_bandpair_tetra_reference &&
                    !dev.tetra_full_gw && !dev.tetra_q2r_diag && !dev.tetra_gamma_cell_average,
                "diagnostic development options must default to off");
        require(dev.thermal_real_tensor && dev.thermal_kms_fold && dev.wing_gpu &&
                    dev.headwing_fast_full_bz && dev.exx_gpu && dev.sigc_ks_fast &&
                    dev.chi0_q_batch_auto && dev.chi0_q_batch_auto_gpu && dev.wc_q_pool,
                "production acceleration options must default to on");
        require(dev.tetra_image_factor == 3 && dev.rpa_lambda == 1.0,
                "default image factor and RPA coupling constant changed");
        parse(path, "tetra_full_gw = true\ntetra_q2r_diag = true\n"
                    "tetra_gamma_cell_average = true\ntetra_image_factor = 5\n"
                    "thermal_kms_fold = false\nthermal_real_tensor = false\n"
                    "direct_chi0_bandpair_diag = true\nwing_gpu = false\n"
                    "headwing_fast_full_bz = false\nexx_gpu = false\n"
                    "sigc_ks_fast = false\nchi0_q_batch_auto = false\n"
                    "chi0_q_batch_auto_gpu = false\nwc_q_pool = false\n"
                    "rpa_lambda = 0.5\n");
        require(dev.tetra_full_gw && dev.tetra_q2r_diag && dev.tetra_gamma_cell_average &&
                    dev.tetra_image_factor == 5 && !dev.thermal_kms_fold &&
                    !dev.thermal_real_tensor && dev.direct_chi0_bandpair_diag &&
                    !dev.wing_gpu && !dev.headwing_fast_full_bz && !dev.exx_gpu &&
                    !dev.sigc_ks_fast && !dev.chi0_q_batch_auto &&
                    !dev.chi0_q_batch_auto_gpu && !dev.wc_q_pool &&
                    dev.rpa_lambda == 0.5,
                "development options were not read from the input file");
        for (const std::string setting : {"tetra_image_factor = 4\n",
                                         "tetra_image_factor = 0\n",
                                         "rpa_lambda = 1.5\n",
                                         "rpa_lambda = -0.1\n"})
        {
            bool rejected = false;
            try { parse(path, setting); }
            catch (const std::runtime_error &) { rejected = true; }
            require(rejected, "invalid development option must be rejected explicitly");
        }
        std::cout << "BACKEND_INPUT_TEST_PASS\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
