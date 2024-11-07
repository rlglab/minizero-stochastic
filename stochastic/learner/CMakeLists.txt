file(GLOB SRCS *.cpp)

find_package(pybind11 REQUIRED)
pybind11_add_module(stochastic_py pybind.cpp ../st_configuration.cpp ${SRCS})
target_link_libraries(
    stochastic_py
    PUBLIC
    config
    learner
    utils
)

target_include_directories(
    learner PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)