add_executable(
  test_input_parser
  test_input_parser.cpp
  ../input_parser.cpp
)
add_test(NAME test_input_parser COMMAND $<TARGET_FILE:test_input_parser>)

add_executable(test_inputfile_backend_options test_inputfile_backend_options.cpp
  ../inputfile.cpp ../input_parser.cpp ../driver.cpp)
target_link_libraries(test_inputfile_backend_options PRIVATE librpa_file_reader rpa_lib)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_inputfile_backend_options PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_inputfile_backend_options
  COMMAND $<TARGET_FILE:test_inputfile_backend_options>
    ${CMAKE_CURRENT_BINARY_DIR}/backend-options.in)
add_test(NAME test_removed_scalapack_options
  COMMAND ${CMAKE_COMMAND}
    -DLIBRPA_DRIVER=$<TARGET_FILE:rpa_exe>
    -DTEST_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/removed-scalapack-options
    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_removed_options.cmake)
add_test(NAME test_mixed_type_ddla_options
  COMMAND ${CMAKE_COMMAND}
    -DLIBRPA_DRIVER=$<TARGET_FILE:rpa_exe>
    -DHAS_DDLA=${LIBRPA_USE_DDLA}
    -DTEST_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/mixed-type-ddla-options
    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_mixed_type_ddla.cmake)

add_executable(test_driver_params test_driver_params.cpp ../driver.cpp)
target_link_libraries(test_driver_params PRIVATE librpa_file_reader)
target_compile_options(test_driver_params PRIVATE -UNDEBUG)
add_test(NAME test_driver_params COMMAND $<TARGET_FILE:test_driver_params>)

add_executable(test_localized_operator_parallel_read test_localized_operator_parallel_read.cpp)
target_link_libraries(test_localized_operator_parallel_read PRIVATE librpa_file_reader)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_localized_operator_parallel_read PRIVATE ${math_libs} ${parallel_libs})
endif()
target_compile_options(test_localized_operator_parallel_read PRIVATE -UNDEBUG)
add_test(NAME test_localized_operator_parallel_read
         COMMAND $<TARGET_FILE:test_localized_operator_parallel_read>)
set_tests_properties(test_localized_operator_parallel_read PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
add_test(NAME test_localized_operator_parallel_read_omp2
         COMMAND $<TARGET_FILE:test_localized_operator_parallel_read>)
set_tests_properties(test_localized_operator_parallel_read_omp2
  PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OMP_DYNAMIC=FALSE")

add_executable(test_bz_mapping test_bz_mapping.cpp)
target_link_libraries(test_bz_mapping PRIVATE librpa_file_reader)
target_compile_options(test_bz_mapping PRIVATE -UNDEBUG)
add_test(NAME test_bz_mapping COMMAND $<TARGET_FILE:test_bz_mapping>)
add_test(NAME test_bz_mapping_mpi COMMAND mpirun -np 2 $<TARGET_FILE:test_bz_mapping>)

# Shrink datasets carry Coulomb matrices in the compressed auxiliary basis.
add_executable(test_shrink_coulomb_basis test_shrink_coulomb_basis.cpp)
target_link_libraries(test_shrink_coulomb_basis PRIVATE librpa_file_reader)
target_compile_options(test_shrink_coulomb_basis PRIVATE -UNDEBUG)
add_test(NAME test_shrink_coulomb_basis COMMAND $<TARGET_FILE:test_shrink_coulomb_basis>)
add_test(NAME test_shrink_coulomb_basis_mpi
         COMMAND mpirun -np 2 $<TARGET_FILE:test_shrink_coulomb_basis>)

add_executable(
  test_velocity_reader
  test_velocity_reader.cpp
  ../driver.cpp
  ../read_data.cpp
  ../reader_2d_coulomb_head.cpp
  ../thermal_occupation_metadata.cpp
)
target_link_libraries(test_velocity_reader PRIVATE librpa_file_reader)
target_compile_options(test_velocity_reader PRIVATE -UNDEBUG)
add_test(NAME test_velocity_reader COMMAND $<TARGET_FILE:test_velocity_reader>)

if(BUILD_SHARED_LIBS)
  foreach(target test_driver_params test_bz_mapping test_velocity_reader test_shrink_coulomb_basis)
    target_link_libraries(${target} PRIVATE ${math_libs} ${parallel_libs})
  endforeach()
endif()

add_executable(test_stru_symops_parser test_stru_symops_parser.cpp ../stru_symops_parser.cpp)
target_link_libraries(test_stru_symops_parser PRIVATE rpa_lib)
add_test(NAME test_stru_symops_parser COMMAND $<TARGET_FILE:test_stru_symops_parser>)

add_executable(
  test_reader_2d_coulomb_head
  test_reader_2d_coulomb_head.cpp
  ../reader_2d_coulomb_head.cpp
)
# Strict 2D assertions must remain active in Release builds.
target_compile_options(test_reader_2d_coulomb_head PRIVATE -UNDEBUG)
add_test(NAME test_reader_2d_coulomb_head COMMAND $<TARGET_FILE:test_reader_2d_coulomb_head>)

add_executable(
  test_root_output_collective
  test_root_output_collective.cpp
  ../reader_sternheimer.cpp
)
target_link_libraries(test_root_output_collective PRIVATE rpa_lib)
target_compile_definitions(test_root_output_collective PRIVATE "LIBRPA_MPI_THREAD_LEVEL=${LIBRPA_MPI_THREAD_LEVEL}")
target_compile_options(test_root_output_collective PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_root_output_collective PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_root_output_collective
         COMMAND mpirun -np 2 $<TARGET_FILE:test_root_output_collective>)

if(LIBRPA_STD_FILESYSTEM_STDCXXFS)
  target_link_libraries(test_reader_2d_coulomb_head PRIVATE stdc++fs)
endif()

add_executable(
  test_reader_sternheimer_qpoints
  test_reader_sternheimer_qpoints.cpp
  ../reader_sternheimer.cpp
  ../reader_sternheimer_qpoints.cpp
  ../rpa_qsum.cpp
)
target_link_libraries(test_reader_sternheimer_qpoints PRIVATE rpa_lib)
target_compile_options(test_reader_sternheimer_qpoints PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_reader_sternheimer_qpoints PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_reader_sternheimer_qpoints
         COMMAND $<TARGET_FILE:test_reader_sternheimer_qpoints>)

add_executable(
  test_reader_sternheimer_partial
  test_reader_sternheimer_partial.cpp
  ../reader_sternheimer.cpp
  ../reader_sternheimer_partial.cpp
)
target_link_libraries(test_reader_sternheimer_partial PRIVATE rpa_lib)
target_compile_options(test_reader_sternheimer_partial PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_reader_sternheimer_partial PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_reader_sternheimer_partial
         COMMAND $<TARGET_FILE:test_reader_sternheimer_partial>)

add_executable(
  test_sternheimer_partial_reconstruction
  test_sternheimer_partial_reconstruction.cpp
  ../sternheimer_partial_reconstruction.cpp
  ../rpa_qsum.cpp
)
target_link_libraries(test_sternheimer_partial_reconstruction PRIVATE rpa_lib)
target_compile_options(test_sternheimer_partial_reconstruction PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_sternheimer_partial_reconstruction PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_sternheimer_partial_reconstruction
         COMMAND $<TARGET_FILE:test_sternheimer_partial_reconstruction>)

add_executable(
  test_rpa_qsum
  test_rpa_qsum.cpp
  ../rpa_qsum.cpp
)
target_compile_options(test_rpa_qsum PRIVATE -UNDEBUG)
add_test(NAME test_rpa_qsum COMMAND $<TARGET_FILE:test_rpa_qsum>)

add_executable(test_gw_occupation_output
  test_gw_occupation_output.cpp
  ../tasks/task_helper.cpp)
target_link_libraries(test_gw_occupation_output PRIVATE rpa_lib)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_gw_occupation_output PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_gw_occupation_output COMMAND $<TARGET_FILE:test_gw_occupation_output>)

add_executable(
  test_bz_sampling_utils
  test_bz_sampling_utils.cpp
  ../bz_sampling_utils.cpp
)
add_test(NAME test_bz_sampling_utils COMMAND $<TARGET_FILE:test_bz_sampling_utils>)

add_executable(test_thermal_occupation_metadata
  test_thermal_occupation_metadata.cpp
  ../thermal_occupation_metadata.cpp
)
target_link_libraries(test_thermal_occupation_metadata PRIVATE rpa_lib)
target_compile_options(test_thermal_occupation_metadata PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_thermal_occupation_metadata PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_thermal_occupation_metadata
         COMMAND $<TARGET_FILE:test_thermal_occupation_metadata>)

add_executable(
  test_reader_fermi_surface_payload
  test_reader_fermi_surface_payload.cpp
  ../reader_fermi_surface_payload.cpp
)
target_link_libraries(test_reader_fermi_surface_payload PRIVATE rpa_lib)
target_compile_options(test_reader_fermi_surface_payload PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_reader_fermi_surface_payload PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_reader_fermi_surface_payload
         COMMAND $<TARGET_FILE:test_reader_fermi_surface_payload>)

add_executable(test_reader_thermal_grid test_reader_thermal_grid.cpp
  ../reader_thermal_grid.cpp ../driver.cpp ../inputfile.cpp ../input_parser.cpp)
target_link_libraries(test_reader_thermal_grid PRIVATE librpa_file_reader rpa_lib)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_reader_thermal_grid PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_reader_thermal_grid COMMAND $<TARGET_FILE:test_reader_thermal_grid>)

add_executable(test_reader_thermal_rpa_grid test_reader_thermal_rpa_grid.cpp
  ../reader_thermal_grid.cpp ../driver.cpp ../inputfile.cpp ../input_parser.cpp)
target_link_libraries(test_reader_thermal_rpa_grid PRIVATE librpa_file_reader rpa_lib)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_reader_thermal_rpa_grid PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_reader_thermal_rpa_grid COMMAND $<TARGET_FILE:test_reader_thermal_rpa_grid>)

add_executable(test_reader_thermal_gw_grid test_reader_thermal_gw_grid.cpp
  ../reader_thermal_gw_grid.cpp ../driver.cpp ../inputfile.cpp ../input_parser.cpp)
target_link_libraries(test_reader_thermal_gw_grid PRIVATE librpa_file_reader rpa_lib)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_reader_thermal_gw_grid PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_reader_thermal_gw_grid COMMAND $<TARGET_FILE:test_reader_thermal_gw_grid>
  ${PROJECT_SOURCE_DIR}/src/test/data/sparse_ir_gw_beta8_g1_w2.dat)
add_test(NAME test_reader_thermal_gw_grid_mpi2
  COMMAND mpirun -np 2 $<TARGET_FILE:test_reader_thermal_gw_grid> --rank-local-failure)
set_tests_properties(test_reader_thermal_gw_grid_mpi2 PROPERTIES PROCESSORS 2 TIMEOUT 60)

foreach(case missing malformed)
  add_test(NAME test_driver_thermal_gw_${case}_mpi2
    COMMAND ${CMAKE_COMMAND}
      -DRPA_EXE=$<TARGET_FILE:rpa_exe> -DMPIEXEC=${MPIEXEC_EXECUTABLE}
      -DCASE=${case} -DWORK_ROOT=${CMAKE_CURRENT_BINARY_DIR}/thermal_gw_failure
      -P ${CMAKE_CURRENT_SOURCE_DIR}/test_thermal_gw_failure.cmake)
  set_tests_properties(test_driver_thermal_gw_${case}_mpi2 PROPERTIES PROCESSORS 2 TIMEOUT 45)
endforeach()
add_executable(test_reader_nao_overlap test_reader_nao_overlap.cpp)
target_link_libraries(test_reader_nao_overlap PRIVATE librpa_file_reader)
target_compile_options(test_reader_nao_overlap PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_reader_nao_overlap PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_reader_nao_overlap COMMAND $<TARGET_FILE:test_reader_nao_overlap>)

add_executable(test_localized_operator_io test_localized_operator_io.cpp)
target_link_libraries(test_localized_operator_io PRIVATE librpa_file_reader)
target_compile_options(test_localized_operator_io PRIVATE -UNDEBUG)
if(BUILD_SHARED_LIBS)
  target_link_libraries(test_localized_operator_io PRIVATE ${math_libs} ${parallel_libs})
endif()
add_test(NAME test_localized_operator_io COMMAND $<TARGET_FILE:test_localized_operator_io>)
