add_library(core STATIC 
    tensor/dimension.cpp
    tensor/tensor.cpp
    graph/node.cpp
    graph/graph.cpp
    graph/sort.cpp
)

target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

set_target_properties(core PROPERTIES POSITION_INDEPENDENT_CODE ON)