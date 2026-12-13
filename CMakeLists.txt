cmake_minimum_required(VERSION 3.15...3.27)

set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum OS X deployment version" FORCE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_HOST_WIN32)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

project(aldakit_project LANGUAGES CXX)

# use ccache if available
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    message(STATUS "Found ccache in ${CCACHE_PROGRAM}")
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_PROGRAM}")
endif()

if (APPLE)
    if (${CMAKE_GENERATOR} MATCHES "Xcode")
            if (${XCODE_VERSION} VERSION_LESS 10)
                message(STATUS "Xcode 10 or higher is required. Please install from the Mac App Store.")
                return ()
            endif ()
    endif ()

    if (NOT CMAKE_OSX_ARCHITECTURES)
        if(CM_MACOS_UNIVERSAL)
            set(CMAKE_OSX_ARCHITECTURES "x86_64;arm64" CACHE STRING "macOS architecture" FORCE)
        else()
            set(CMAKE_OSX_ARCHITECTURES ${CMAKE_SYSTEM_PROCESSOR} CACHE STRING "macOS architecture" FORCE)
        endif()
        message("CMAKE_OSX_ARCHITECTURES set to ${CMAKE_OSX_ARCHITECTURES}")
    endif()
endif()

# scikit-build-core sets SKBUILD_SABI_COMPONENT for abi3 builds. Requiring it
# fails the build rather than letting nanobind fall back to a version-specific
# extension inside an abi3-tagged wheel.
find_package(Python 3.12
  REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/nanobind)

# libremidi configuration
set(LIBREMIDI_HEADER_ONLY ON)
set(LIBREMIDI_NO_BOOST ON)
set(LIBREMIDI_NO_NETWORK ON)
# aldakit opens ports with the MIDI 1.0 default, WinMM on Windows. The Windows
# MIDI Services and UWP back-ends download NuGet packages at configure time,
# and a removed package (the MIDI 2 preview, October 2026) breaks the build.
set(LIBREMIDI_NO_WINMIDI ON)
set(LIBREMIDI_NO_WINUWP ON)

# libremidi builds without ALSA if its headers are missing, which gives a
# Linux wheel that cannot play MIDI. Fail the build instead.
if(UNIX AND NOT APPLE)
    find_package(ALSA REQUIRED)
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libremidi)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src)
