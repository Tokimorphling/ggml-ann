## ggml-ann tests

add_executable(test_index_flat
    test_index_flat.cc
)

target_link_libraries(test_index_flat PRIVATE
    ggml-ann-lib
)

add_test(NAME test_index_flat COMMAND test_index_flat)

add_executable(test_clustering
    test_clustering.cc
)

target_link_libraries(test_clustering PRIVATE
    ggml-ann-lib
)

add_test(NAME test_clustering COMMAND test_clustering)
