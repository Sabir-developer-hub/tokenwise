cmake_minimum_required(VERSION 3.20)
project(tokenwise CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(tokenwise_core src/model.cpp src/ops.cpp src/transformer.cpp src/sampler.cpp
  src/tokenizer.cpp src/threads.cpp src/kernels.cpp)
target_include_directories(tokenwise_core PUBLIC src)
find_package(Threads REQUIRED)
target_link_libraries(tokenwise_core PUBLIC Threads::Threads)

# SIMD kernels: compiled with AVX2 + FMA on x86-64, used only if the CPU has them
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
  target_sources(tokenwise_core PRIVATE src/kernels_avx2.cpp)
  target_compile_definitions(tokenwise_core PUBLIC TW_HAVE_AVX2)
  if(MSVC)
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

# the OpenAI-compatible HTTP server
add_library(tokenwise_server src/json.cpp src/http.cpp src/server.cpp)
target_link_libraries(tokenwise_server PUBLIC tokenwise_core)
if(WIN32)
  target_link_libraries(tokenwise_server PUBLIC ws2_32)
endif()

add_executable(tokenwise src/main.cpp)
target_link_libraries(tokenwise PRIVATE tokenwise_server)

enable_testing()
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE tokenwise_core)
add_test(NAME engine COMMAND test_engine ${CMAKE_SOURCE_DIR}/tests/fixtures)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE tokenwise_core)
add_test(NAME tokenizer COMMAND test_tokenizer ${CMAKE_SOURCE_DIR}/tests/fixtures)

add_executable(test_server tests/test_server.cpp)
target_link_libraries(test_server PRIVATE tokenwise_server)
add_test(NAME server COMMAND test_server ${CMAKE_SOURCE_DIR}/tests/fixtures)

# the API over real HTTP, from Python's standard library (no packages needed)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME http COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/test_http.py
           $<TARGET_FILE:tokenwise> ${CMAKE_SOURCE_DIR}/tests/fixtures/smol_tok.tw)
endif()
