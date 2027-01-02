cmake_policy(SET CMP0057 NEW)
set(cases missing malformed valid occupation_mismatch beta_mismatch
         spin_polarized nonuniform_kweights)
if(NOT CASE IN_LIST cases)
  message(FATAL_ERROR "CASE must be one of ${cases}")
endif()
if(NOT MPIEXEC)
  # Legacy cmake.inc configurations do not necessarily call find_package(MPI).
  unset(MPIEXEC)
  unset(MPIEXEC CACHE)
  find_program(MPIEXEC NAMES mpiexec mpirun)
  if(NOT MPIEXEC)
    message(FATAL_ERROR "A working mpiexec or mpirun is required for this test")
  endif()
endif()
string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef suffix)
set(work "${WORK_ROOT}/${CASE}_${suffix}")
file(MAKE_DIRECTORY "${work}")
string(CONCAT input
  "task = rpa\ntfgrids_type = fd_matsubara\nnfreq = 2\n"
  "fn_thermal_gw_grid = thermal_gw.dat\n")
if(CASE STREQUAL "beta_mismatch")
  # A self-consistent beta=4 tau grid; the frozen GW fixture declares beta=8.
  string(APPEND input "fn_thermal_tau_grid = thermal_tau.dat\n")
  file(WRITE "${work}/thermal_tau.dat"
    "LIBRPA_THERMAL_TAU_V1\nsparse-ir 2.1.4\nB exp_plus integral\n"
    "4 2 1e-10\n3 2\n0.5\n1\n3\n"
    "0\n1 0\n2 0\n1 0\n"
    "1\n1 2\n-3 -1\n2 -1\n")
endif()
file(WRITE "${work}/librpa.in" "${input}")
# No producer sidecar: band_out itself supplies mu, eigenvalues, occupations
# and dimensions. Two half-filled states at mu=0 give exact FD occupations
# at any positive kBT, so they pass the beta=8 (kBT=0.125 Ha) reference.
set(band_out "1\n1\n2\n2\n0\n1 1\n1 1 0 0\n2 1 0 0\n")
set(bz_sampling "1 1 1\n1 1\n1 1 0 0 0 0 0 0 1 1\n")
if(CASE STREQUAL "occupation_mismatch")
  # Energies -0.1/+0.1 Ha at kBT=0.125 require f=0.689974/0.310026,
  # but both stored occupations are half-filled. The electron count is
  # unchanged, so only the Fermi-Dirac sample check can detect this.
  set(band_out "1\n1\n2\n2\n0\n1 1\n1 1 -0.1 -2.72114\n2 1 0.1 2.72114\n")
elseif(CASE STREQUAL "spin_polarized")
  # n_spins=2 gives max_occupation_per_band=1: half-filled states at mu=0
  # store 0.5 per band instead of 2*0.5=1 in the spin-degenerate case.
  string(CONCAT band_out "1\n2\n2\n2\n0\n"
    "1 1\n1 0.5 0 0\n2 0.5 0 0\n"
    "1 2\n1 0.5 0 0\n2 0.5 0 0\n")
elseif(CASE STREQUAL "nonuniform_kweights")
  # Two SCF k-points with normalized BZ weights 0.25/0.75. The band_out
  # occupations carry the k-star multiplicity (nk*weight_k = 0.5/1.5),
  # so the normalized occupation is still 0.5 at mu=0 for every state.
  string(CONCAT band_out "2\n1\n2\n2\n0\n"
    "1 1\n1 0.5 0 0\n2 0.5 0 0\n"
    "2 1\n1 1.5 0 0\n2 1.5 0 0\n")
  string(CONCAT bz_sampling "4 1 1\n2 2\n"
    "1 0.25 0 0 0 0 0 0 1 1\n"
    "2 0.75 0.25 0 0 1.5707963267948966 0 0 2 2\n")
endif()
file(WRITE "${work}/band_out" "${band_out}")
file(WRITE "${work}/stru_out"
  "1 0 0\n0 1 0\n0 0 1\n"
  "6.283185307179586 0 0\n0 6.283185307179586 0\n0 0 6.283185307179586\n"
  "1\n0 0 0 1\n")
file(WRITE "${work}/bz_sampling_out" "${bz_sampling}")
if(NOT (CASE STREQUAL "missing" OR CASE STREQUAL "malformed"))
  if(NOT GW_FIXTURE OR NOT EXISTS "${GW_FIXTURE}")
    message(FATAL_ERROR "GW_FIXTURE is required for a successful grid read")
  endif()
  configure_file("${GW_FIXTURE}" "${work}/thermal_gw.dat" COPYONLY)
endif()
if(CASE STREQUAL "malformed")
  file(WRITE "${work}/thermal_gw.dat" "LIBRPA_THERMAL_GW_V2\n")
  set(expected "external thermal GW grid ./thermal_gw.dat: unsupported version")
elseif(CASE STREQUAL "missing")
  set(expected "cannot open external thermal GW grid: ./thermal_gw.dat")
endif()

execute_process(
  COMMAND "${MPIEXEC}" -np 2 "${CMAKE_COMMAND}" -E env
          OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "${RPA_EXE}"
  WORKING_DIRECTORY "${work}"
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 30)
set(log "case=${CASE}\nwork=${work}\nexit=${result}\n${output}\n${error}")
if(NOT LOG_FILE)
  set(LOG_FILE "${work}/launcher.log")
endif()
get_filename_component(log_directory "${LOG_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${log_directory}")
file(WRITE "${LOG_FILE}" "${log}")
if(NOT result MATCHES "^[0-9]+$" OR result STREQUAL "0")
  message(FATAL_ERROR "Expected a nonzero normal exit, got '${result}'; see ${LOG_FILE}")
endif()
set(success_cases valid spin_polarized nonuniform_kweights)
set(required "Error: libRPA failed")
if(CASE STREQUAL "missing" OR CASE STREQUAL "malformed")
  list(APPEND required
    "finite-T grid input validation failed on rank 0: ${expected}"
    "finite-T grid input validation failed on rank 1: ${expected}")
elseif(CASE IN_LIST success_cases)
  list(APPEND required
    "Finite-T grid contract validated (kBT = 1.2500000000e-01 Ha, beta = 8.0000000000e+00 1/Ha)"
    "finite-T grid contract validated; calculation support is deferred to a later step")
elseif(CASE STREQUAL "occupation_mismatch")
  list(APPEND required
    "finite-T grid input validation failed on rank 0: band occupation is inconsistent with thermal metadata"
    "finite-T grid input validation failed on rank 1: band occupation is inconsistent with thermal metadata")
elseif(CASE STREQUAL "beta_mismatch")
  list(APPEND required
    "finite-T grid input validation failed on rank 0: thermal tau and GW grids report different beta"
    "finite-T grid input validation failed on rank 1: thermal tau and GW grids report different beta")
endif()
foreach(item IN LISTS required)
  string(FIND "${log}" "${item}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "Missing '${item}'; see ${LOG_FILE}")
  endif()
endforeach()
# A successfully validated contract must stop before basis/eigenvector/RI I/O.
if(CASE IN_LIST success_cases)
  string(TOLOWER "${log}" lower_log)
  foreach(forbidden "basis (wave-function and auxiliary)" "cannot infer basis dimensions"
      "successfully read eigenvector files" "actual parallel routing used")
    string(FIND "${lower_log}" "${forbidden}" found)
    if(NOT found EQUAL -1)
      message(FATAL_ERROR "Deferred path fell through to '${forbidden}'; see ${LOG_FILE}")
    endif()
  endforeach()
endif()
# Supplemental only: Open MPI 5 can omit missing-finalize diagnostics for nonzero exits.
# This integration test verifies the input error, not that MPI_Finalize was called.
string(TOLOWER "${log}" lower_log)
if(lower_log MATCHES "exit(ed|ing) improperly|without calling.*finalize|mpi_abort|segmentation fault|exited on signal")
  message(FATAL_ERROR "MPI did not exit cleanly; see ${LOG_FILE}")
endif()
message(STATUS "Expected ${CASE} thermal-grid input outcome on both MPI ranks; log: ${LOG_FILE}")
