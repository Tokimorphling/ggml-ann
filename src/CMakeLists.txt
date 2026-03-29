## ggml-ann library
add_library(ggml-ann-lib STATIC
    Index.cc
    IndexFlat.cc
    IndexIVF.cc
    IndexIVFFlat.cc
    IndexPQ.cc
    IndexIVFPQ.cc
    GGMLCompute.cc
    ProductQuantizer.cc
    InvertedLists.cc
    Clustering.cpp
    ClusteringInitialization.cpp
    Utils.cpp
)

target_include_directories(ggml-ann-lib PUBLIC
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(ggml-ann-lib PUBLIC
    ggml
)

# Required so the static library can be linked into the Python .so module
set_target_properties(ggml-ann-lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Alias for cleaner usage
add_library(gann::gann ALIAS ggml-ann-lib)
