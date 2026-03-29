#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <ggml-ann/IndexFlat.h>
#include <ggml-ann/GGMLCompute.h>

namespace py = pybind11;
using namespace gann;

// Helper to convert py::array to raw pointers
template <typename T>
const T* get_ptr(const py::array_t<T>& arr) {
    py::buffer_info info = arr.request();
    return static_cast<const T*>(info.ptr);
}

template <typename T>
T* get_mut_ptr(py::array_t<T>& arr) {
    py::buffer_info info = arr.request();
    return static_cast<T*>(info.ptr);
}

PYBIND11_MODULE(ggml_ann, m) {
    m.doc() = "ggml-ann Python bindings";

    m.def("backend_name", []() {
        return std::string(GGMLContext::get_default().backend_name());
    }, "Return the active GGML backend name");

    // Bind MetricType
    py::enum_<MetricType>(m, "MetricType")
        .value("METRIC_INNER_PRODUCT", MetricType::METRIC_INNER_PRODUCT)
        .value("METRIC_L2", MetricType::METRIC_L2)
        .export_values();

    // Bind Base Index class
    // We do not expose constructors for the abstract base class.
    py::class_<Index>(m, "Index")
        .def_property_readonly("d", [](const Index& idx) { return idx.d; })
        .def_property_readonly("ntotal", [](const Index& idx) { return idx.ntotal; })
        .def_property_readonly("is_trained", [](const Index& idx) { return idx.is_trained; })
        .def_property_readonly("metric_type", [](const Index& idx) { return idx.metric_type; })
        
        .def("train", [](Index& idx, py::array_t<float, py::array::c_style | py::array::forcecast> x) {
            auto buf = x.request();
            if (buf.ndim != 2 || buf.shape[1] != idx.d) {
                throw std::invalid_argument("Input array must be 2D with shape (n, d)");
            }
            idx.train(buf.shape[0], static_cast<const float*>(buf.ptr));
        }, "Train the index with a set of vectors")
        
        .def("add", [](Index& idx, py::array_t<float, py::array::c_style | py::array::forcecast> x) {
            auto buf = x.request();
            if (buf.ndim != 2 || buf.shape[1] != idx.d) {
                throw std::invalid_argument("Input array must be 2D with shape (n, d)");
            }
            idx.add(buf.shape[0], static_cast<const float*>(buf.ptr));
        }, "Add vectors to the index")
        
        .def("search", [](const Index& idx, py::array_t<float, py::array::c_style | py::array::forcecast> x, int k) {
            auto buf = x.request();
            if (buf.ndim != 2 || buf.shape[1] != idx.d) {
                throw std::invalid_argument("Input query array must be 2D with shape (n, d)");
            }
            
            idx_t nq = buf.shape[0];
            
            // Allocate output numpy arrays
            auto distances = py::array_t<float>({nq, (idx_t)k});
            auto labels = py::array_t<idx_t>({nq, (idx_t)k});
            
            // Perform search
            idx.search(nq, 
                       static_cast<const float*>(buf.ptr), 
                       k, 
                       get_mut_ptr(distances), 
                       get_mut_ptr(labels));
                       
            // Return as tuple (distances, labels)
            return py::make_tuple(distances, labels);
        }, "Search for the k nearest neighbors")
        
        .def("reset", &Index::reset, "Clear all vectors from the index")
        
        .def("reconstruct", [](const Index& idx, idx_t key) {
            auto result = py::array_t<float>({(idx_t)idx.d});
            idx.reconstruct(key, get_mut_ptr(result));
            return result;
        }, "Reconstruct a vector given its id");

    // Bind IndexFlat
    py::class_<IndexFlat, Index>(m, "IndexFlat")
        .def(py::init<int, MetricType>(), py::arg("d"), py::arg("metric") = MetricType::METRIC_L2);

    // Bind IndexFlatL2
    py::class_<IndexFlatL2, IndexFlat>(m, "IndexFlatL2")
        .def(py::init<int>(), py::arg("d"));

    // Bind IndexFlatIP
    py::class_<IndexFlatIP, IndexFlat>(m, "IndexFlatIP")
        .def(py::init<int>(), py::arg("d"));
}
