# Select Voro++ when LIBRPA_USE_VORO is enabled: parent target, explicit source,
# prebuilt installation, or managed source from thirdparty/manifest.cmake.
set(LIBRPA_VORO_TARGET "")
if(LIBRPA_USE_VORO)
  librpa_thirdparty_path(VORO_SOURCE_DIR _voro_user_source)
  librpa_thirdparty_path(VORO_PATH _voro_prefix)
  if(_voro_user_source AND _voro_prefix)
    message(FATAL_ERROR "voro: VORO_SOURCE_DIR and VORO_PATH are mutually exclusive")
  endif()

  if(TARGET VORO::voro++)
    set(LIBRPA_VORO_TARGET VORO::voro++)
    set(_voro_status target)
  elseif(TARGET voro::voro)
    set(LIBRPA_VORO_TARGET voro::voro)
    set(_voro_status target)
  elseif(_voro_user_source)
    if(NOT EXISTS "${_voro_user_source}/src/voro++.hh" OR
        NOT EXISTS "${_voro_user_source}/src/cell.cc")
      message(FATAL_ERROR "voro: invalid VORO_SOURCE_DIR=${_voro_user_source}; expected src/voro++.hh and src/cell.cc. No download fallback is allowed for an explicit path.")
    endif()
    librpa_thirdparty_use_path(voro "${_voro_user_source}" _voro_source_dir _voro_status)
  elseif(_voro_prefix)
    librpa_thirdparty_warn_installed(voro "${_voro_prefix}"
      "leave VORO_PATH empty" VORO_SOURCE_DIR)
    unset(VORO_DIR CACHE)
    unset(VORO_DIR)
    find_package(VORO CONFIG QUIET PATHS
      "${_voro_prefix}/lib/cmake/VORO"
      "${_voro_prefix}/lib64/cmake/VORO"
      NO_DEFAULT_PATH)
    if(TARGET VORO::voro++)
      set(LIBRPA_VORO_TARGET VORO::voro++)
    else()
      find_path(_voro_include_dir NAMES voro++.hh
        PATHS "${_voro_prefix}/include" "${_voro_prefix}/include/voro++"
        NO_DEFAULT_PATH)
      find_library(_voro_library NAMES voro++
        PATHS "${_voro_prefix}/lib" "${_voro_prefix}/lib64"
        NO_DEFAULT_PATH)
      if(NOT _voro_include_dir OR NOT _voro_library)
        message(FATAL_ERROR "voro: invalid VORO_PATH=${_voro_prefix}; expected voro++.hh and libvoro++")
      endif()
      add_library(librpa_external_voro UNKNOWN IMPORTED)
      set_target_properties(librpa_external_voro PROPERTIES
        IMPORTED_LOCATION "${_voro_library}"
        INTERFACE_INCLUDE_DIRECTORIES "${_voro_include_dir}")
      set(LIBRPA_VORO_TARGET librpa_external_voro)
    endif()
    set(_voro_status installed)
  else()
    librpa_thirdparty_prepare(voro _voro_source_dir _voro_status)
  endif()

  if(_voro_status MATCHES "^(managed|pinned|overlay|unpinned)$")
    set(_voro_sources
      "${_voro_source_dir}/src/c_loops.cc"
      "${_voro_source_dir}/src/cell.cc"
      "${_voro_source_dir}/src/common.cc"
      "${_voro_source_dir}/src/container.cc"
      "${_voro_source_dir}/src/container_prd.cc"
      "${_voro_source_dir}/src/pre_container.cc"
      "${_voro_source_dir}/src/unitcell.cc"
      "${_voro_source_dir}/src/v_base.cc"
      "${_voro_source_dir}/src/v_compute.cc"
      "${_voro_source_dir}/src/wall.cc"
    )
    add_library(librpa_thirdparty_voro STATIC ${_voro_sources})
    set_target_properties(librpa_thirdparty_voro PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CXX_STANDARD 17
      CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(librpa_thirdparty_voro PUBLIC "${_voro_source_dir}/src")
    set(LIBRPA_VORO_TARGET librpa_thirdparty_voro)
  endif()

  get_property(_voro_version GLOBAL PROPERTY LIBRPA_THIRDPARTY_voro_VERSION)
  string(APPEND LIBRPA_THIRDPARTY_SUMMARY "voro=${_voro_status}")
  if(_voro_status MATCHES "^(managed|pinned|overlay)$")
    string(APPEND LIBRPA_THIRDPARTY_SUMMARY "(${_voro_version})")
  elseif(_voro_status STREQUAL "installed")
    string(APPEND LIBRPA_THIRDPARTY_SUMMARY "(${_voro_prefix})")
  endif()
  string(APPEND LIBRPA_THIRDPARTY_SUMMARY " ")
  message(STATUS "voro: ${_voro_status}, target=${LIBRPA_VORO_TARGET}")
endif()
message(STATUS "Use Voro++                     : ${LIBRPA_USE_VORO}")
