pybind11_add_module(ggml_ann bindings.cc)

target_link_libraries(ggml_ann PRIVATE
    ggml-ann-lib
)

# Optional: Set the output name (e.g., to drop the .cpython... suffix if desired, but default is fine)
# set_target_properties(ggml_ann PROPERTIES FOLDER "Python")
