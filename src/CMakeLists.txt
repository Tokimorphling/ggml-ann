## ggml-ann library

set(GANN_INDEX_SOURCES
    Index.cc
    IndexFlat.cc
    IndexIVF.cc
    IndexIVFFlat.cc
    IndexPQ.cc
    IndexIVFPQ.cc
    ProductQuantizer.cc
    InvertedLists.cc
)

set(GANN_RUNTIME_SOURCES
    compute/GGMLComputeCommon.cpp
    compute/GGMLComputeCpu.cpp
    compute/GGMLComputeStreaming.cpp
    compute/GGMLComputeSearch.cpp
    Utils.cpp
)

set(GANN_CLUSTERING_SOURCES
    clustering/ClusteringCommon.cpp
    clustering/ClusteringTrain.cpp
    clustering/ClusteringVariants.cpp
    ClusteringInitialization.cpp
)

set(GANN_SOURCES
    ${GANN_INDEX_SOURCES}
    ${GANN_RUNTIME_SOURCES}
    ${GANN_CLUSTERING_SOURCES}
)

if(GANN_ENABLE_ANE)
    list(APPEND GANN_SOURCES
        ane/ANEHybridPlan.cpp
        ane/ANEHybridSearch.cpp
        ${CMAKE_SOURCE_DIR}/thirdparties/ANE/bridge/ane_bridge.m
    )
endif()

add_library(ggml-ann-lib STATIC
    ${GANN_SOURCES}
)

target_include_directories(ggml-ann-lib PUBLIC
    ${CMAKE_SOURCE_DIR}/include
)

if(GANN_ENABLE_ANE)
    target_include_directories(ggml-ann-lib PRIVATE
        ${CMAKE_SOURCE_DIR}/thirdparties/ANE/bridge
    )
    target_compile_definitions(ggml-ann-lib PRIVATE
        GANN_USE_ANE=1
    )
    target_compile_options(ggml-ann-lib PRIVATE
        $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc -Wno-deprecated-declarations>
    )
endif()

target_link_libraries(ggml-ann-lib PUBLIC
    ggml
)

if(GANN_ENABLE_ANE)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(IOSURFACE_FRAMEWORK IOSurface REQUIRED)
    target_link_libraries(ggml-ann-lib PRIVATE
        ${FOUNDATION_FRAMEWORK}
        ${IOSURFACE_FRAMEWORK}
        ${CMAKE_DL_LIBS}
    )
endif()

if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(ggml-ann-lib PRIVATE
        ${ACCELERATE_FRAMEWORK}
    )
endif()

# Required so the static library can be linked into the Python .so module
set_target_properties(ggml-ann-lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Alias for cleaner usage
add_library(gann::gann ALIAS ggml-ann-lib)
