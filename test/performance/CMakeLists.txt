
include(cstone_add_performance_test)

cstone_add_performance_test(octree.cpp octree_perf)
cstone_add_performance_test(peers.cpp peers_perf)
cstone_add_performance_test(example.cpp example)

# Example: link HDF5 to a target (uncomment and adapt as needed)
target_include_directories(example PRIVATE ${HDF5_INCLUDE_DIRS})
target_link_libraries(example PRIVATE ${HDF5_LIBRARIES} ${HDF5_CXX_LIBRARIES})

#if(CMAKE_CUDA_COMPILER OR CMAKE_HIP_COMPILER)
if(CMAKE_CUDA_COMPILER) # disabled for HIP
    # uses the OpenMP implementation of thrust::sort_by_key
    cstone_add_performance_test(hilbert.cpp hilbert_perf)
    if (CMAKE_CUDA_COMPILER)
        target_link_libraries(hilbert_perf PRIVATE CUDA::cudart)
    else ()
        #set_source_files_properties(hilbert.cpp PROPERTIES LANGUAGE HIP)
        target_link_libraries(hilbert_perf PRIVATE OpenMP::OpenMP_CXX hip::host)
    endif ()
endif ()

if(CMAKE_CUDA_COMPILER OR CMAKE_HIP_COMPILER)
    cstone_add_cuda_performance_test(neighbor_driver.cu neighbors_test_gpu)
    cstone_add_cuda_performance_test(octree.cu octree_perf_gpu)
    cstone_add_cuda_performance_test(hilbert.cu hilbert_perf_gpu)

    if (CMAKE_CUDA_COMPILER)
        set_source_files_properties(octree.cu PROPERTIES COMPILE_OPTIONS --expt-relaxed-constexpr)
    endif()
endif()
