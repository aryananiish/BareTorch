add_library(graph STATIC node.cpp graph.cpp)

# if depends on utils outside current dir
target_include_directories(graph PUBLIC ${PROJECT_SOURCE_DIR}/src)

set_target_properties(graph PROPERTIES POSITION_INDEPENDENT_CODE ON)