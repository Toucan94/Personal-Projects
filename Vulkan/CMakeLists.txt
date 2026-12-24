cmake_minimum_required(VERSION 3.10)

project(Vulkan_Tutorial)

set(CMAKE_CXX_STANDARD 20)

find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(tinyobjloader CONFIG REQUIRED)

find_program(SLANGC_EXECUTABLE slangc HINTS $ENV{VULKAN_SDK}/bin REQUIRED)
message(STATUS "slangc: ${SLANGC_EXECUTABLE}")

# === Code taken straight from the tutorial files

# Try to find the package using pkg-config first
find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
  pkg_check_modules(PC_stb QUIET stb)
endif()

# Find the include directory
find_path(stb_INCLUDE_DIR
  NAMES stb_image.h
  PATHS
    ${PC_stb_INCLUDE_DIRS}
    /usr/include
    /usr/local/include
    $ENV{VULKAN_SDK}/include
    ${ANDROID_NDK}/sources/third_party
  PATH_SUFFIXES stb
)

# If the include directory wasn't found, use FetchContent to download and build
if(NOT stb_INCLUDE_DIR)
  # If not found, use FetchContent to download and build
  include(FetchContent)

  message(STATUS "stb_image.h not found, fetching from GitHub...")
  FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG master  # stb doesn't use version tags, so we use master
  )

  # Set policy to suppress the deprecation warning
  if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
  endif()

  # Populate the content
  FetchContent_GetProperties(stb)
  if(NOT stb_POPULATED)
    FetchContent_Populate(stb)
  endif()

  # stb is a header-only library with no CMakeLists.txt, so we just need to set the include directory
  set(stb_INCLUDE_DIR ${stb_SOURCE_DIR})
endif()

# Set the variables
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(stb 
  REQUIRED_VARS stb_INCLUDE_DIR
)

if(stb_FOUND)
  set(stb_INCLUDE_DIRS ${stb_INCLUDE_DIR})

  # Create an imported target
  if(NOT TARGET stb::stb)
    add_library(stb::stb INTERFACE IMPORTED)
    set_target_properties(stb::stb PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${stb_INCLUDE_DIRS}"
    )
  endif()
endif()

mark_as_advanced(stb_INCLUDE_DIR)

# ===

add_executable(Main src/main.cpp)

target_compile_definitions(Main PRIVATE
    VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
    VULKAN_HPP_HANDLE_ERROR_OUT_OF_DATE_AS_SUCCESS
    SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders/"
    TEXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/textures/"
    MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models/"
)

function (add_slang_shader_target TARGET)
    cmake_parse_arguments("SHADER" "" "" "SOURCES" ${ARGN})
    set (SHADERS_DIR ${CMAKE_CURRENT_LIST_DIR}/shaders)
    set (ENTRY_POINTS -entry vertMain -entry fragMain)
    add_custom_command(
            OUTPUT ${SHADERS_DIR}/slang.spv
            COMMAND ${SLANGC_EXECUTABLE} ${SHADER_SOURCES} -target spirv -profile spirv_1_4 -emit-spirv-directly -fvk-use-entrypoint-name ${ENTRY_POINTS} -o slang.spv
            WORKING_DIRECTORY ${SHADERS_DIR}
            DEPENDS ${SHADER_SOURCES}
            COMMENT "Compiling Slang Shaders"
            VERBATIM
    )
    add_custom_target(${TARGET} DEPENDS ${SHADERS_DIR}/slang.spv)
endfunction()

add_slang_shader_target(MainShaders SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/shaders/shader.slang)
add_dependencies(Main MainShaders)

target_link_libraries(Main PRIVATE
    Vulkan::Vulkan
    glfw
    glm::glm
    stb::stb
)
