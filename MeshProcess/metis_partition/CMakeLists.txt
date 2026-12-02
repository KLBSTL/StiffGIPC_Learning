cmake_minimum_required(VERSION 3.18)
find_package(Eigen3 REQUIRED)
add_library(metis_partition STATIC)

file(GLOB_RECURSE metis_partition_SOURCE CONFIGURE_DEPENDS 
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp" 
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h")

target_sources(metis_partition PRIVATE ${metis_partition_SOURCE})
target_include_directories(metis_partition PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

target_link_libraries(metis_partition PRIVATE metis Eigen3::Eigen)
if(NOT DEFINED GIPC_ASSET_ROOT)
    set(GIPC_ASSET_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../Assets")
endif()
target_compile_definitions(metis_partition PRIVATE ASSETS_DIR="${GIPC_ASSET_ROOT}/")
target_compile_definitions(metis_partition PRIVATE OUTPUT_DIR="${GIPC_ASSET_ROOT}/sorted_mesh/")
target_compile_features(metis_partition PRIVATE cxx_std_17)

source_group(TREE "${CMAKE_CURRENT_LIST_DIR}" FILES ${metis_partition_SOURCE})
set_target_properties(metis_partition PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
set_target_properties(metis_partition PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)



