file(GLOB SRCS *.cpp)

find_package(pybind11 REQUIRED)
pybind11_add_module(stochastic_py pybind.cpp ${SRCS})
target_link_libraries(
    stochastic_py
    PUBLIC
    config
    learner
)