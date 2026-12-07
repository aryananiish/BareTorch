add_library(tensor STATIC tensor.cpp dimension.cpp)

# if depends on utils outside current dir
target_include_directories(tensor PUBLIC ${PROJECT_SOURCE_DIR}/src)

set_target_properties(tensor PROPERTIES POSITION_INDEPENDENT_CODE ON)