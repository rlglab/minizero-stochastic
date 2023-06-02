file(GLOB SRCS *.cpp)

add_executable(stochastic ${SRCS})
target_link_libraries(
    stochastic
    actor
    console
    network
    ${TORCH_LIBRARIES}
)