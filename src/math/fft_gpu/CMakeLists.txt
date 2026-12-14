# Keep device compiler flags out of the host C++ and Fortran targets.
if(LIBRPA_USE_CUDA)
  add_library(spatial_fft_gpu OBJECT kernel.cu)
else()
  set_source_files_properties(kernel.cu PROPERTIES LANGUAGE HIP)
  add_library(spatial_fft_gpu OBJECT kernel.cu)
  set_target_properties(spatial_fft_gpu PROPERTIES HIP_STANDARD 17)
endif()
set_target_properties(spatial_fft_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
