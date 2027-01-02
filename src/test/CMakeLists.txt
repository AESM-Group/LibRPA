# a simple macro to add source, include, link main library and run test
# see also
# - https://stackoverflow.com/questions/53868015/avoid-repetitive-cmake-code-with-multiple-targets
# - https://stackoverflow.com/questions/19278510/cmake-ctest-add-test-command-appends-extra-quotes-to-my-command-parameters
macro(config_test TARGET NUMPROC)
  add_executable(${TARGET} ${TARGET}.cpp)
  # Numerical tests must retain their assertions in Release builds.
  if(MSVC)
    target_compile_options(${TARGET} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${TARGET} PRIVATE -UNDEBUG)
  endif()
  target_compile_definitions(${TARGET} PRIVATE "LIBRPA_MPI_THREAD_LEVEL=${LIBRPA_MPI_THREAD_LEVEL}")
  target_link_libraries(${TARGET} PRIVATE rpa_lib)
  if(LIBRPA_BUNDLED_ELPA_PROJECT_TARGET)
    # Tests include LibRPA headers directly, including base_blacs.h.
    add_dependencies(${TARGET} ${LIBRPA_BUNDLED_ELPA_PROJECT_TARGET})
  endif()
  # Math and MPI symbols will have been included in rpa_lib for static library case.
  # Only link them when shared library is built.
  if(BUILD_SHARED_LIBS)
    target_link_libraries(${TARGET} PRIVATE ${math_libs} ${parallel_libs})
  endif()
  if(${NUMPROC} GREATER 1)
    # message("parallel test")
    add_test(
      NAME ${TARGET}
      COMMAND mpirun -np ${NUMPROC} $<TARGET_FILE:${TARGET}>
    )
  else()
    # message("serial test")
    add_test(
      NAME ${TARGET}
      COMMAND $<TARGET_FILE:${TARGET}>
    )
  endif()
endmacro()

# add serial tests
config_test(test_la_connector_single_rank 1)
config_test(test_spatial_fft 1)
config_test(test_bvk_projection 1)
set_tests_properties(test_spatial_fft PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OMP_MAX_ACTIVE_LEVELS=1")
config_test(test_wc_cholesky 4)
config_test(test_wc_direct_solver 4)
add_test(NAME test_wc_direct_solver_serial COMMAND $<TARGET_FILE:test_wc_direct_solver>)
if(LIBRPA_USE_CUDA OR LIBRPA_USE_HIP)
  add_test(NAME test_wc_direct_solver_gpu COMMAND mpirun -np 4 $<TARGET_FILE:test_wc_direct_solver> --gpu)
  set_tests_properties(test_wc_direct_solver_gpu PROPERTIES TIMEOUT 120)
endif()
add_test(NAME test_wc_cholesky_serial COMMAND $<TARGET_FILE:test_wc_cholesky>)
if(IntelMKL_FOUND)
  # MKL PZGETRF reports INFO=0 for the exactly singular test system;
  # see "Run tests" in docs/user_guide/install.md.
  set_tests_properties(test_wc_cholesky PROPERTIES DISABLED TRUE)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_compile_definitions(test_la_connector_single_rank PRIVATE LIBRPA_TEST_LOCAL_LAPACK_DISPATCH)
  foreach(symbol psgemm_ pdgemm_ pcgemm_ pzgemm_ pssyev_ pdsyev_ pcheev_ pzheev_
                 pdgetrf_ pzgetrf_ pdgesv_ pzgesv_ pdposv_ pzposv_
                 pspotrf_ pdpotrf_ pcpotrf_ pzpotrf_ pspotrs_ pdpotrs_ pcpotrs_ pzpotrs_
                 psgetrs_ pdgetrs_ pcgetrs_ pzgetrs_)
    target_link_options(test_la_connector_single_rank PRIVATE "LINKER:--wrap=${symbol}")
  endforeach()
endif()
add_test(NAME test_la_connector_single_rank_subcommunicators
  COMMAND mpirun -np 4 $<TARGET_FILE:test_la_connector_single_rank>)
config_test(test_linear_algebra_options 1)
if(LIBRPA_USE_DDLA AND LIBRPA_USE_LIBRI)
  config_test(test_rpa_gamma_lu 4)
  set_tests_properties(test_rpa_gamma_lu PROPERTIES TIMEOUT 60)
endif()
if(LIBRPA_USE_DDLA)
  config_test(test_ddla_cpu_connector 4)
  config_test(test_ddla_empty_connector 4)
  add_test(NAME test_ddla_empty_connector_serial COMMAND $<TARGET_FILE:test_ddla_empty_connector>)
  add_test(NAME test_ddla_empty_connector_rectangular
    COMMAND mpirun -np 2 $<TARGET_FILE:test_ddla_empty_connector>)
  add_test(NAME test_ddla_cpu_connector_serial COMMAND $<TARGET_FILE:test_ddla_cpu_connector>)
  add_test(NAME test_ddla_cpu_connector_rectangular
    COMMAND mpirun -np 2 $<TARGET_FILE:test_ddla_cpu_connector>)
endif()
if(LIBRPA_USE_CUDA OR LIBRPA_USE_HIP)
  config_test(test_ddla_connector 4)
  config_test(test_headwing_rewrite 4)
  add_test(NAME test_headwing_rewrite_serial COMMAND $<TARGET_FILE:test_headwing_rewrite>)
  add_test(NAME test_headwing_rewrite_rectangular
    COMMAND mpirun -np 2 $<TARGET_FILE:test_headwing_rewrite>)
  set_tests_properties(test_headwing_rewrite test_headwing_rewrite_serial
    test_headwing_rewrite_rectangular PROPERTIES TIMEOUT 300)
  add_test(NAME test_ddla_connector_serial COMMAND $<TARGET_FILE:test_ddla_connector>)
  add_test(NAME test_ddla_connector_rectangular
    COMMAND mpirun -np 2 $<TARGET_FILE:test_ddla_connector>)
endif()

foreach(target
    test_analycont
    test_atom
    test_atomic_basis
    test_base_utility
    test_blas_lapack
    test_complexmatrix
    test_coulmat
    test_epsilon_symmetry_blocks
    test_fitting
    test_io
    test_symmetry_context
    test_si_density_symmetry
    test_task_helper
    test_thermal_occupation
    test_arbitrary_float
    test_geometry
    test_lebedev_laikov
    test_libri_utils
    # test_librpa
    test_matrix
    test_matrix_m
    test_meanfield
    test_pbc
    test_profiler
    test_qpe_solver
    test_qsgw_correlation_potential
    test_rsh
    test_rpa_headwing
    test_rpa_logdet
    test_sternheimer_rpa
    test_sternheimer_symmetry
    test_sternheimer_qsum
    test_symmetry
    test_symmetry_spin_kernel
    test_timefreq
    test_vector3
    test_wigner_rotation
    )
  config_test(${target} 1)
endforeach()

if(LIBRPA_USE_CUDA OR LIBRPA_USE_HIP)
  foreach(np 1 2 4)
    add_test(NAME test_rpa_headwing_device_np${np}
      COMMAND mpirun -np ${np} $<TARGET_FILE:test_rpa_headwing> --headwing-device)
    set_tests_properties(test_rpa_headwing_device_np${np} PROPERTIES TIMEOUT 300)
  endforeach()
endif()

add_test(NAME test_qpe_solver_mpi
  COMMAND mpirun -np 4 $<TARGET_FILE:test_qpe_solver>)
set_tests_properties(test_qpe_solver_mpi PROPERTIES TIMEOUT 60)

# These suites use standard assert() and must remain active in Release builds.
target_compile_options(test_sternheimer_rpa PRIVATE -UNDEBUG)
target_compile_options(test_sternheimer_symmetry PRIVATE -UNDEBUG)
# Numerical Coulomb collection and complete magnetic operators.
add_test(NAME test_coulmat_mpi COMMAND mpirun -np 4 $<TARGET_FILE:test_coulmat>)
set_tests_properties(test_coulmat_mpi PROPERTIES TIMEOUT 120)
if(LIBRPA_USE_LIBRI)
  config_test(test_magnetic_gw_model 1)
  add_test(NAME test_magnetic_gw_model_mpi COMMAND mpirun -np 4 $<TARGET_FILE:test_magnetic_gw_model>)
endif()

target_sources(test_task_helper PRIVATE ../../driver/tasks/task_helper.cpp)
# add 4-process tests
foreach(target
  test_atomic_basis_blacs
  test_base_mpi
  test_blacs
  test_dataset
  test_epsilon
  test_matrix_m_mpi
  test_meanfield_mpi
  test_kpoint_blacs_parallel_context
  test_shared_memory_mpi
  )
  config_test(${target} 4)
endforeach()

add_test(NAME test_epsilon_gpu_grid_missing_dimension
  COMMAND mpirun -np 4 $<TARGET_FILE:test_epsilon> --headwing-gpu-grid 1)
set_tests_properties(test_epsilon_gpu_grid_missing_dimension
  PROPERTIES WILL_FAIL TRUE PROCESSORS 4 TIMEOUT 60)
if(NOT LIBRPA_USE_LIBRI OR (NOT LIBRPA_USE_CUDA AND NOT LIBRPA_USE_HIP))
  add_test(NAME test_epsilon_gpu_grid_unsupported_build
    COMMAND mpirun -np 4 $<TARGET_FILE:test_epsilon> --headwing-gpu-grid 1 4)
  set_tests_properties(test_epsilon_gpu_grid_unsupported_build
    PROPERTIES WILL_FAIL TRUE PROCESSORS 4 TIMEOUT 60)
endif()

# Some processes own no block columns. Check that the matrix helpers do not
# index the empty row buffer (libstdc++ assertions) and do not pass its null
# data pointer to memcpy (trapping nonnull-attribute sanitizer).
target_compile_definitions(test_matrix_m_mpi PRIVATE _GLIBCXX_ASSERTIONS)
include(CheckCXXSourceCompiles)
set(_librpa_nonnull_trap_flags
  -fsanitize=nonnull-attribute -fsanitize-trap=nonnull-attribute)
list(JOIN _librpa_nonnull_trap_flags " " CMAKE_REQUIRED_FLAGS)
check_cxx_source_compiles("int main() { return 0; }"
  LIBRPA_CXX_HAS_NONNULL_TRAP)
unset(CMAKE_REQUIRED_FLAGS)
if(LIBRPA_CXX_HAS_NONNULL_TRAP)
  target_compile_options(test_matrix_m_mpi PRIVATE ${_librpa_nonnull_trap_flags})
  target_link_options(test_matrix_m_mpi PRIVATE ${_librpa_nonnull_trap_flags})
endif()

target_compile_options(test_rpa_headwing PRIVATE -UNDEBUG)
# The symmetry-context and k-BLACS symmetry-restore suites assert the k-star
# rotation conventions; keep them active in Release builds as well.
target_compile_options(test_symmetry_context PRIVATE -UNDEBUG)
target_compile_options(test_symmetry PRIVATE -UNDEBUG)
target_compile_options(test_meanfield PRIVATE -UNDEBUG)
target_compile_options(test_meanfield_mpi PRIVATE -UNDEBUG)
set_tests_properties(test_symmetry_context test_si_density_symmetry
  test_meanfield test_meanfield_mpi PROPERTIES LABELS "symmetry")

if(LIBRPA_USE_LIBRI)
  config_test(test_wc_qparallel 4)
  target_compile_options(test_wc_qparallel PRIVATE -UNDEBUG)
  add_test(NAME test_wc_qparallel_serial COMMAND $<TARGET_FILE:test_wc_qparallel>)
  set_tests_properties(test_wc_qparallel test_wc_qparallel_serial
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1" TIMEOUT 120)
  if(LIBRPA_USE_DDLA)
    add_test(NAME test_wc_qparallel_cpu_ddla
      COMMAND mpirun -np 4 $<TARGET_FILE:test_wc_qparallel> --cpu-ddla)
    set_tests_properties(test_wc_qparallel_cpu_ddla PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1"
      PROCESSORS 4 TIMEOUT 120)
  endif()
  config_test(test_strict_2d_gw_wc 4)
  target_compile_options(test_strict_2d_gw_wc PRIVATE -UNDEBUG)
  add_test(NAME test_strict_2d_gw_wc_serial COMMAND $<TARGET_FILE:test_strict_2d_gw_wc>)
  add_test(NAME test_strict_2d_gw_wc_empty_rank
    COMMAND mpirun -np 3 $<TARGET_FILE:test_strict_2d_gw_wc>)
  add_test(NAME test_strict_2d_gw_wc_kpara
    COMMAND mpirun -np 4 $<TARGET_FILE:test_strict_2d_gw_wc> --kpara)
  set_tests_properties(test_strict_2d_gw_wc test_strict_2d_gw_wc_serial test_strict_2d_gw_wc_empty_rank test_strict_2d_gw_wc_kpara
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1" TIMEOUT 60)
  set_tests_properties(test_strict_2d_gw_wc_kpara PROPERTIES PROCESSORS 4)
endif()

# A replicated q-star Coulomb map is loaded locally. Distributed blocks enter the
# additive LibRI communication once. Use square BLACS groups: two ranks form
# two 1x1 groups, while four ranks exercise the production 2x2 BLACS layout.
if(LIBRPA_USE_LIBRI)
  config_test(test_exx_coulomb_ownership 1)
  target_compile_options(test_exx_coulomb_ownership PRIVATE -UNDEBUG)
  if(BUILD_SHARED_LIBS)
    target_compile_definitions(test_exx_coulomb_ownership PRIVATE LIBRPA_TEST_SHARED_LIBS)
  endif()
  config_test(test_gw_shrink 4)
  set_tests_properties(test_gw_shrink PROPERTIES LABELS "gw;libri" TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=1")
  config_test(test_sigc_matrix_output 1)
  target_compile_options(test_sigc_matrix_output PRIVATE -UNDEBUG)
  foreach(nproc 2 4)
    add_test(NAME test_exx_coulomb_ownership_mpi${nproc}
      COMMAND mpirun -np ${nproc} $<TARGET_FILE:test_exx_coulomb_ownership>)
    add_test(NAME test_sigc_matrix_output_mpi${nproc}
      COMMAND mpirun -np ${nproc} $<TARGET_FILE:test_sigc_matrix_output>)
  endforeach()
  set_tests_properties(test_exx_coulomb_ownership test_exx_coulomb_ownership_mpi2
    test_exx_coulomb_ownership_mpi4 PROPERTIES LABELS "symmetry;exx" TIMEOUT 120)
  set_tests_properties(test_sigc_matrix_output test_sigc_matrix_output_mpi2
    test_sigc_matrix_output_mpi4 PROPERTIES LABELS "gw;io" TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=1")

  # Restart from a checkpoint written with another number of ranks. The first two tests
  # write into one directory in turn (four ranks, then two), so that the files of ranks 2
  # and 3 are leftovers; the restarts must use only the files of the last run. Another
  # pair writes with one rank and restarts with four, so that some ranks read no file.
  # The one-rank restart deliberately reads <write-dir>_two_blocks, the
  # sibling directory an older version of the projection fixture overwrote.
  set(_sigc_exe $<TARGET_FILE:test_sigc_matrix_output>)
  set(_sigc_restart_dir sigc_xnp_r1_two_blocks)
  add_test(NAME test_sigc_xnp_write4
    COMMAND mpirun -np 4 ${_sigc_exe} --write-dir ${_sigc_restart_dir} --clean)
  add_test(NAME test_sigc_xnp_write2_over4
    COMMAND mpirun -np 2 ${_sigc_exe} --write-dir ${_sigc_restart_dir})
  add_test(NAME test_sigc_xnp_restart1_from2
    COMMAND mpirun -np 1 ${_sigc_exe} --write-dir sigc_xnp_r1
            --restart-dir ${_sigc_restart_dir} --clean)
  add_test(NAME test_sigc_xnp_restart4_from2
    COMMAND mpirun -np 4 ${_sigc_exe} --write-dir sigc_xnp_r4a
            --restart-dir ${_sigc_restart_dir} --clean)
  add_test(NAME test_sigc_xnp_write1
    COMMAND mpirun -np 1 ${_sigc_exe} --write-dir sigc_xnp_one --clean)
  add_test(NAME test_sigc_xnp_restart4_from1
    COMMAND mpirun -np 4 ${_sigc_exe} --write-dir sigc_xnp_r4b
            --restart-dir sigc_xnp_one --clean)
  set_tests_properties(test_sigc_xnp_write4 PROPERTIES FIXTURES_SETUP sigc_xnp_written4)
  set_tests_properties(test_sigc_xnp_write2_over4 PROPERTIES
    FIXTURES_REQUIRED sigc_xnp_written4 FIXTURES_SETUP sigc_xnp_over4)
  set_tests_properties(test_sigc_xnp_restart1_from2 test_sigc_xnp_restart4_from2 PROPERTIES
    FIXTURES_REQUIRED sigc_xnp_over4)
  set_tests_properties(test_sigc_xnp_write1 PROPERTIES FIXTURES_SETUP sigc_xnp_written1)
  set_tests_properties(test_sigc_xnp_restart4_from1 PROPERTIES
    FIXTURES_REQUIRED sigc_xnp_written1)
  set_tests_properties(
    test_sigc_xnp_write4 test_sigc_xnp_write2_over4 test_sigc_xnp_restart1_from2
    test_sigc_xnp_restart4_from2 test_sigc_xnp_write1 test_sigc_xnp_restart4_from1
    PROPERTIES LABELS "gw;io" TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1")
endif()

add_test(NAME test_rpa_logdet_mpi
  COMMAND mpirun -np 4 $<TARGET_FILE:test_rpa_logdet>)
add_test(NAME test_rpa_headwing_mpi
  COMMAND mpirun -np 4 $<TARGET_FILE:test_rpa_headwing>)
set_tests_properties(test_rpa_headwing_mpi PROPERTIES TIMEOUT 120)
config_test(test_headwing_descriptor 2)
set_tests_properties(test_headwing_descriptor PROPERTIES TIMEOUT 30)

# TODO(minye): make use of GTest

target_compile_definitions(test_si_density_symmetry PRIVATE
  SI_DENSITY_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/data/si_k444_density_reference.txt")

config_test(test_matrix_power_scalar 1)
add_test(NAME test_matrix_power_scalar_mpi COMMAND mpirun -np 4 $<TARGET_FILE:test_matrix_power_scalar>)
if(NOT LIBRPA_USE_DDLA)
  add_test(NAME test_matrix_power_ddla_fallback
    COMMAND mpirun -np 4 $<TARGET_FILE:test_matrix_power_scalar> ddla)
endif()
if(NOT LIBRPA_USE_ELPA)
  add_test(NAME test_matrix_power_elpa_fallback
    COMMAND mpirun -np 4 $<TARGET_FILE:test_matrix_power_scalar> elpa)
endif()
if(LIBRPA_USE_ELPA)
  foreach(np 1 4)
    add_test(NAME test_matrix_power_elpa_np${np}
      COMMAND mpirun -np ${np} $<TARGET_FILE:test_matrix_power_scalar> elpa)
  endforeach()
endif()
if(LIBRPA_USE_DDLA)
  set(_matrix_power_ddla_backends cpu)
  foreach(np 1 4)
    foreach(solver scalapack ddla elpa)
      add_test(NAME test_matrix_power_linear_ddla_${solver}_np${np}
        COMMAND mpirun -np ${np} $<TARGET_FILE:test_matrix_power_scalar> ${solver} cpu ddla)
    endforeach()
  endforeach()
  if(LIBRPA_USE_CUDA OR LIBRPA_USE_HIP)
    list(APPEND _matrix_power_ddla_backends gpu)
  endif()
  foreach(np 1 2 4)
    foreach(backend IN LISTS _matrix_power_ddla_backends)
      add_test(NAME test_matrix_power_ddla_${backend}_np${np}
        COMMAND mpirun -np ${np} $<TARGET_FILE:test_matrix_power_scalar> ddla ${backend})
    endforeach()
  endforeach()
endif()
if(LIBRPA_USE_CUDA OR LIBRPA_USE_HIP)
  foreach(np 1 4)
    add_test(NAME test_matrix_power_scalapack_gpu_np${np}
      COMMAND mpirun -np ${np} $<TARGET_FILE:test_matrix_power_scalar> scalapack gpu)
    if(LIBRPA_USE_ELPA)
      add_test(NAME test_matrix_power_elpa_gpu_np${np}
        COMMAND mpirun -np ${np} $<TARGET_FILE:test_matrix_power_scalar> elpa gpu)
    endif()
  endforeach()
endif()

# QSGW controls exercise fixed-reference state updates and their MPI ownership.
foreach(target
    test_qsgw_fixed_basis
    test_qsgw_effective_hamiltonian
    test_qsgw_occupation
    test_qsgw_convergence
    test_qsgw_hamiltonian_cut
    test_qsgw_symmetry_validation)
  config_test(${target} 1)
endforeach()
config_test(test_qsgw_fixed_basis_mpi 4)
config_test(test_qsgw_distributed_matrix 4)

if(LIBRPA_USE_LIBRI)
  config_test(test_crpa_window_input 1)
  foreach(target
      test_crpa_band_response
      test_crpa_soc
      test_pair_density_vertex
      test_crpa_screening)
    config_test(${target} 1)
    add_test(NAME ${target}_mpi COMMAND mpirun -np 4 $<TARGET_FILE:${target}>)
  endforeach()
  # One of three ranks has no local rows of the two-function auxiliary basis.
  add_test(NAME test_crpa_screening_empty_rank
    COMMAND mpirun -np 3 $<TARGET_FILE:test_crpa_screening>)
  config_test(test_crpa_model 1)
endif()

if(LIBRPA_LIBRI_HAS_HARTREE)
  config_test(test_hartree 1)
  add_test(NAME test_hartree_mpi2 COMMAND mpirun -np 2 $<TARGET_FILE:test_hartree>)
  add_test(NAME test_hartree_mpi4 COMMAND mpirun -np 4 $<TARGET_FILE:test_hartree>)
  set_tests_properties(test_hartree test_hartree_mpi2 test_hartree_mpi4
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1" TIMEOUT 180)
endif()

config_test(test_conventional_chi0 1)
add_test(NAME test_conventional_chi0_mpi2 COMMAND mpirun -np 2 $<TARGET_FILE:test_conventional_chi0>)
add_test(NAME test_conventional_chi0_mpi4 COMMAND mpirun -np 4 $<TARGET_FILE:test_conventional_chi0>)
set_tests_properties(test_conventional_chi0 test_conventional_chi0_mpi2 test_conventional_chi0_mpi4
  PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1" TIMEOUT 120)
add_test(NAME test_conventional_chi0_omp2 COMMAND $<TARGET_FILE:test_conventional_chi0>)
set_tests_properties(test_conventional_chi0_omp2
  PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OMP_MAX_ACTIVE_LEVELS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1" TIMEOUT 120)

if(LIBRPA_USE_LIBRI)
  config_test(test_libri_output_filter 1)
  set_tests_properties(test_libri_output_filter PROPERTIES LABELS "symmetry;exx;gw" TIMEOUT 30)
endif()

# Benchmark-only optional phase hooks use runtime dlsym lookup, including in
# non-PIE executables whose weak undefined calls can be linked to address zero.
foreach(_probe_target test_meanfield_mpi test_pair_density_vertex test_crpa_soc test_headwing_rewrite)
  if(TARGET ${_probe_target})
    target_link_libraries(${_probe_target} PRIVATE ${CMAKE_DL_LIBS})
  endif()
endforeach()

# Exercise normalization at the public boundary, including raw method defaults.
if(TARGET test_crpa_soc AND LIBRPA_USE_DDLA)
  foreach(np 1 4)
    add_test(NAME test_crpa_public_options_cpu_np${np}
      COMMAND mpirun -np ${np} $<TARGET_FILE:test_crpa_soc> --public-api-cpu)
    set_tests_properties(test_crpa_public_options_cpu_np${np} PROPERTIES
      TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endforeach()
  if(LIBRPA_USE_CUDA OR LIBRPA_USE_HIP)
    foreach(np 1 4)
      add_test(NAME test_crpa_public_options_gpu_np${np}
        COMMAND mpirun -np ${np} $<TARGET_FILE:test_crpa_soc> --public-api-gpu)
      set_tests_properties(test_crpa_public_options_gpu_np${np} PROPERTIES
        TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
  endif()
endif()
