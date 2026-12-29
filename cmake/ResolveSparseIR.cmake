# Select a parent target, then source, installation, and managed source.
librpa_thirdparty_path(SPARSEIR_SOURCE_DIR _sparseir_user_source)
librpa_thirdparty_path(SPARSEIR_PATH _sparseir_prefix)
librpa_thirdparty_path(LIBXPREC_SOURCE_DIR _libxprec_user_source)

if(_sparseir_user_source AND _sparseir_prefix)
  message(FATAL_ERROR "sparseir: SPARSEIR_SOURCE_DIR and SPARSEIR_PATH are mutually exclusive")
endif()

get_property(_librpa_known_thirdparty GLOBAL PROPERTY LIBRPA_THIRDPARTY_NAMES)
set(_sparseir_in_manifest FALSE)
if("sparseir" IN_LIST _librpa_known_thirdparty)
  set(_sparseir_in_manifest TRUE)
endif()

if(TARGET sparseir::sparseir)
  set(LIBRPA_SPARSEIR_TARGET sparseir::sparseir)
  set(_sparseir_status target)
elseif(TARGET sparseir)
  set(LIBRPA_SPARSEIR_TARGET sparseir)
  set(_sparseir_status target)
elseif(_sparseir_user_source)
  if(NOT EXISTS "${_sparseir_user_source}/CMakeLists.txt")
    message(FATAL_ERROR
      "sparseir: invalid SPARSEIR_SOURCE_DIR=${_sparseir_user_source}; missing CMakeLists.txt. "
      "No download fallback is allowed for an explicit path.")
  endif()
  if(_sparseir_in_manifest)
    librpa_thirdparty_use_path(sparseir "${_sparseir_user_source}" _sparseir_source_dir _sparseir_status)
  else()
    set(_sparseir_source_dir "${_sparseir_user_source}")
    set(_sparseir_status unpinned)
  endif()
elseif(_sparseir_prefix)
  # Ignore cached package locations from a different installation.
  unset(sparseir_DIR CACHE)
  unset(sparseir_DIR)
  unset(libsparseir_DIR CACHE)
  unset(libsparseir_DIR)

  find_package(sparseir CONFIG QUIET PATHS "${_sparseir_prefix}" NO_DEFAULT_PATH)
  if(NOT TARGET sparseir::sparseir AND NOT TARGET sparseir)
    find_package(libsparseir CONFIG QUIET PATHS "${_sparseir_prefix}" NO_DEFAULT_PATH)
  endif()

  if(TARGET sparseir::sparseir)
    set(LIBRPA_SPARSEIR_TARGET sparseir::sparseir)
  elseif(TARGET sparseir)
    set(LIBRPA_SPARSEIR_TARGET sparseir)
  else()
    unset(_sparseir_include_dir CACHE)
    unset(_sparseir_library CACHE)
    find_path(_sparseir_include_dir
      NAMES sparseir/sparseir.h
      PATHS "${_sparseir_prefix}/include"
      NO_DEFAULT_PATH)
    find_library(_sparseir_library
      NAMES sparseir libsparseir
      PATHS "${_sparseir_prefix}/lib" "${_sparseir_prefix}/lib64"
      NO_DEFAULT_PATH)
    if(NOT _sparseir_include_dir OR NOT _sparseir_library)
      message(FATAL_ERROR
        "sparseir: installation ${_sparseir_prefix} does not provide sparseirConfig.cmake "
        "or sparseir/sparseir.h + libsparseir "
        "(include=${_sparseir_include_dir}, library=${_sparseir_library})")
    endif()
    add_library(sparseir::sparseir UNKNOWN IMPORTED)
    set_target_properties(sparseir::sparseir PROPERTIES
      IMPORTED_LOCATION "${_sparseir_library}"
      INTERFACE_INCLUDE_DIRECTORIES "${_sparseir_include_dir}")
    set(LIBRPA_SPARSEIR_TARGET sparseir::sparseir)
  endif()

  librpa_thirdparty_warn_installed(sparseir "${_sparseir_prefix}"
    "leave SPARSEIR_PATH empty" SPARSEIR_SOURCE_DIR)
  set(_sparseir_status installed)
elseif(_sparseir_in_manifest)
  librpa_thirdparty_prepare(sparseir _sparseir_source_dir _sparseir_status)
else()
  message(FATAL_ERROR
    "sparseir: LIBRPA_USE_SPARSEIR=ON was requested, but sparseir is not yet pinned in "
    "thirdparty/manifest.cmake. Provide one of:\n"
    "  -DSPARSEIR_SOURCE_DIR=/path/to/libsparseir (and optionally -DLIBXPREC_SOURCE_DIR=/path/to/libxprec for offline builds)\n"
    "  -DSPARSEIR_PATH=/path/to/libsparseir-install\n"
    "or add a pinned sparseir entry to thirdparty/manifest.cmake.")
endif()

if(_sparseir_status MATCHES "^(managed|pinned|overlay|unpinned)$")
  # Keep the prefix selected by LibRPA or its parent project.
  set(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT OFF)

  # Keep the vendored libsparseir build focused on the C/C++ library.
  set(SPARSEIR_BUILD_TESTING OFF CACHE BOOL "Build libsparseir tests" FORCE)
  set(SPARSEIR_BUILD_FORTRAN OFF CACHE BOOL "Build libsparseir Fortran bindings" FORCE)

  if(_libxprec_user_source)
    if(NOT EXISTS "${_libxprec_user_source}/CMakeLists.txt")
      message(FATAL_ERROR
        "sparseir: invalid LIBXPREC_SOURCE_DIR=${_libxprec_user_source}; missing CMakeLists.txt.")
    endif()
    set(FETCHCONTENT_SOURCE_DIR_LIBXPREC "${_libxprec_user_source}"
      CACHE PATH "Local libxprec source tree for libsparseir" FORCE)
  elseif("libxprec" IN_LIST _librpa_known_thirdparty)
    librpa_thirdparty_prepare(libxprec _libxprec_source_dir _libxprec_status)
    set(FETCHCONTENT_SOURCE_DIR_LIBXPREC "${_libxprec_source_dir}"
      CACHE PATH "Managed libxprec source tree for libsparseir" FORCE)
  endif()

  add_subdirectory("${_sparseir_source_dir}" "${CMAKE_CURRENT_BINARY_DIR}/thirdparty/sparseir-build")
  if(TARGET sparseir::sparseir)
    set(LIBRPA_SPARSEIR_TARGET sparseir::sparseir)
  elseif(TARGET sparseir)
    set(LIBRPA_SPARSEIR_TARGET sparseir)
  else()
    message(FATAL_ERROR
      "sparseir: source tree ${_sparseir_source_dir} did not define target sparseir::sparseir or sparseir")
  endif()
endif()

string(APPEND LIBRPA_THIRDPARTY_SUMMARY "sparseir=${_sparseir_status}")
if(_sparseir_status STREQUAL "installed")
  string(APPEND LIBRPA_THIRDPARTY_SUMMARY "(${_sparseir_prefix})")
endif()
string(APPEND LIBRPA_THIRDPARTY_SUMMARY " ")
message(STATUS "sparseir: ${_sparseir_status}, target=${LIBRPA_SPARSEIR_TARGET}")
