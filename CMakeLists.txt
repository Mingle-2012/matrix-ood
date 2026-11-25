cmake_minimum_required(VERSION 3.22)
project(matrix_ood VERSION 1.0.0 LANGUAGES CXX)

option(MATRIX_NATIVE "Enable the instruction sets supported by the build CPU" ON)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(OpenBLAS REQUIRED IMPORTED_TARGET openblas)

add_executable(matrix_ood src/main.cpp)
target_compile_features(matrix_ood PRIVATE cxx_std_20)
target_include_directories(matrix_ood SYSTEM PRIVATE third_party/ngfix)
target_link_libraries(matrix_ood PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX
    PkgConfig::OpenBLAS Threads::Threads)
if(MATRIX_NATIVE)
    target_compile_options(matrix_ood PRIVATE -march=native)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
    add_test(NAME ood_smoke COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke.py" "$<TARGET_FILE:matrix_ood>")
    set_tests_properties(ood_smoke PROPERTIES ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1" TIMEOUT 120)
endif()
