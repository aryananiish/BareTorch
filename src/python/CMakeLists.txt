find_package(Python 3 REQUIRED COMPONENTS Interpreter Development)
find_package(Boost REQUIRED COMPONENTS python3)

add_library(baretorch MODULE baretorch.cpp)

target_link_libraries(baretorch PRIVATE tensor Boost::python3 Python::Module)

set_target_properties(baretorch PROPERTIES PREFIX "")