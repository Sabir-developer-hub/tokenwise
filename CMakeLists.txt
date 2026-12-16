cmake_minimum_required(VERSION 3.20)
project(tokenwise CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(tokenwise_core src/model.cpp src/ops.cpp src/transformer.cpp src/sampler.cpp
  src/tokenizer.cpp)
target_include_directories(tokenwise_core PUBLIC src)

add_executable(tokenwise src/main.cpp)
target_link_libraries(tokenwise PRIVATE tokenwise_core)

enable_testing()
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE tokenwise_core)
add_test(NAME engine COMMAND test_engine ${CMAKE_SOURCE_DIR}/tests/fixtures)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE tokenwise_core)
add_test(NAME tokenizer COMMAND test_tokenizer ${CMAKE_SOURCE_DIR}/tests/fixtures)
