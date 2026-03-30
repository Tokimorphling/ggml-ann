#include <ggml-ann/Clustering.h>
#include <ggml-ann/ClusteringInitialization.h>
#include <ggml-ann/GGMLCompute.h>
#include <ggml-ann/IndexFlat.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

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

    m.def(
            "backend_name",
            []() {
                return std::string(GGMLContext::get_default().backend_name());
            },
            "Return the active GGML backend name");

    // Bind MetricType
    py::enum_<MetricType>(m, "MetricType")
            .value("METRIC_INNER_PRODUCT", MetricType::METRIC_INNER_PRODUCT)
            .value("METRIC_L2", MetricType::METRIC_L2)
            .export_values();

    // Bind Base Index class
    // We do not expose constructors for the abstract base class.
    py::class_<Index>(m, "Index")
            .def_property_readonly("d", [](const Index& idx) { return idx.d; })
            .def_property_readonly(
                    "ntotal", [](const Index& idx) { return idx.ntotal; })
            .def_property_readonly(
                    "is_trained",
                    [](const Index& idx) { return idx.is_trained; })
            .def_property_readonly(
                    "metric_type",
                    [](const Index& idx) { return idx.metric_type; })

            .def(
                    "train",
                    [](Index& idx,
                       py::array_t<
                               float,
                               py::array::c_style | py::array::forcecast> x) {
                        auto buf = x.request();
                        if (buf.ndim != 2 || buf.shape[1] != idx.d) {
                            throw std::invalid_argument(
                                    "Input array must be 2D with shape (n, d)");
                        }
                        idx.train(
                                buf.shape[0],
                                static_cast<const float*>(buf.ptr));
                    },
                    "Train the index with a set of vectors")

            .def(
                    "add",
                    [](Index& idx,
                       py::array_t<
                               float,
                               py::array::c_style | py::array::forcecast> x) {
                        auto buf = x.request();
                        if (buf.ndim != 2 || buf.shape[1] != idx.d) {
                            throw std::invalid_argument(
                                    "Input array must be 2D with shape (n, d)");
                        }
                        idx.add(buf.shape[0],
                                static_cast<const float*>(buf.ptr));
                    },
                    "Add vectors to the index")

            .def(
                    "search",
                    [](const Index& idx,
                       py::array_t<
                               float,
                               py::array::c_style | py::array::forcecast> x,
                       int                                                k) {
                        auto buf = x.request();
                        if (buf.ndim != 2 || buf.shape[1] != idx.d) {
                            throw std::invalid_argument(
                                    "Input query array must be 2D with shape (n, d)");
                        }

                        idx_t nq = buf.shape[0];

                        // Allocate output numpy arrays
                        auto distances = py::array_t<float>({nq, (idx_t)k});
                        auto labels = py::array_t<idx_t>({nq, (idx_t)k});

                        // Perform search
                        idx.search(
                                nq,
                                static_cast<const float*>(buf.ptr),
                                k,
                                get_mut_ptr(distances),
                                get_mut_ptr(labels));

                        // Return as tuple (distances, labels)
                        return py::make_tuple(distances, labels);
                    },
                    "Search for the k nearest neighbors")

            .def("reset", &Index::reset, "Clear all vectors from the index")

            .def(
                    "reconstruct",
                    [](const Index& idx, idx_t key) {
                        auto result = py::array_t<float>({(idx_t)idx.d});
                        idx.reconstruct(key, get_mut_ptr(result));
                        return result;
                    },
                    "Reconstruct a vector given its id");

    // Bind IndexFlat
    py::class_<IndexFlat, Index>(m, "IndexFlat")
            .def(py::init<int, MetricType>(),
                 py::arg("d"),
                 py::arg("metric") = MetricType::METRIC_L2);

    // Bind IndexFlatL2
    py::class_<IndexFlatL2, IndexFlat>(m, "IndexFlatL2")
            .def(py::init<int>(), py::arg("d"));

    // Bind IndexFlatIP
    py::class_<IndexFlatIP, IndexFlat>(m, "IndexFlatIP")
            .def(py::init<int>(), py::arg("d"));

    // ========================================================================
    // Clustering Initialization Method
    // ========================================================================
    py::enum_<ClusteringInitMethod>(m, "ClusteringInitMethod")
            .value("RANDOM",
                   ClusteringInitMethod::RANDOM,
                   "Random sampling from dataset")
            .value("KMEANS_PLUS_PLUS",
                   ClusteringInitMethod::KMEANS_PLUS_PLUS,
                   "k-means++ initialization")
            .value("AFK_MC2",
                   ClusteringInitMethod::AFK_MC2,
                   "AFK-MC2 Markov chain initialization")
            .export_values();

    // ========================================================================
    // ClusteringInitialization
    // ========================================================================
    py::class_<ClusteringInitialization>(m, "ClusteringInitialization")
            .def(py::init<size_t, size_t>(),
                 py::arg("d"),
                 py::arg("k"),
                 "Initialize centroid initializer with dimension d and k centroids")
            .def_readwrite(
                    "d", &ClusteringInitialization::d, "Vector dimension")
            .def_readwrite(
                    "k", &ClusteringInitialization::k, "Number of centroids")
            .def_readwrite(
                    "method",
                    &ClusteringInitialization::method,
                    "Initialization method")
            .def_readwrite(
                    "seed", &ClusteringInitialization::seed, "Random seed")
            .def_readwrite(
                    "afkmc2_chain_length",
                    &ClusteringInitialization::afkmc2_chain_length,
                    "Chain length for AFK-MC2")
            .def(
                    "init_centroids",
                    [](ClusteringInitialization&              init,
                       py::array_t<float, py::array::c_style> x,
                       size_t n_existing_centroids,
                       py::array_t<float, py::array::c_style>
                               existing_centroids) {
                        auto buf = x.request();
                        if (buf.ndim != 2 ||
                            buf.shape[1] != static_cast<ssize_t>(init.d)) {
                            throw std::invalid_argument(
                                    "Input array must be 2D with shape (n, d)");
                        }

                        auto centroids = py::array_t<float>({init.k, init.d});

                        const float* existing_ptr = nullptr;
                        if (n_existing_centroids > 0) {
                            auto existing_buf_info =
                                    existing_centroids.request();
                            if (existing_buf_info.ndim != 2 ||
                                existing_buf_info.shape[1] !=
                                        static_cast<ssize_t>(init.d)) {
                                throw std::invalid_argument(
                                        "existing_centroids must be 2D with shape (n_existing, d)");
                            }
                            if (static_cast<size_t>(
                                        existing_buf_info.shape[0]) !=
                                n_existing_centroids) {
                                throw std::invalid_argument(
                                        "existing_centroids row count must "
                                        "match n_existing_centroids");
                            }
                            existing_ptr = static_cast<const float*>(
                                    existing_buf_info.ptr);
                        }

                        init.init_centroids(
                                buf.shape[0],
                                static_cast<const float*>(buf.ptr),
                                get_mut_ptr(centroids),
                                n_existing_centroids,
                                existing_ptr);

                        return centroids;
                    },
                    py::arg("x"),
                    py::arg("n_existing_centroids") = 0,
                    py::arg("existing_centroids") = py::array_t<float>(),
                    "Initialize k centroids from n input vectors")
            .def(
                    "init_centroids_simple",
                    [](ClusteringInitialization&              init,
                       py::array_t<float, py::array::c_style> x) {
                        auto buf = x.request();
                        if (buf.ndim != 2 ||
                            buf.shape[1] != static_cast<ssize_t>(init.d)) {
                            throw std::invalid_argument(
                                    "Input array must be 2D with shape (n, d)");
                        }

                        auto centroids = py::array_t<float>({init.k, init.d});

                        init.init_centroids(
                                buf.shape[0],
                                static_cast<const float*>(buf.ptr),
                                get_mut_ptr(centroids));

                        return centroids;
                    },
                    py::arg("x"),
                    "Initialize k centroids from n input vectors (simple version without existing "
                    "centroids)");

    // ========================================================================
    // Clustering
    // ========================================================================
    py::class_<Clustering>(m, "Clustering")
            .def(py::init<int, int>(),
                 py::arg("d"),
                 py::arg("k"),
                 "Create clustering with dimension d and k clusters")
            .def(py::init<int, int, const ClusteringParameters&>(),
                 py::arg("d"),
                 py::arg("k"),
                 py::arg("cp"),
                 "Create clustering with parameters")
            .def_readwrite("d", &Clustering::d, "Dimension of vectors")
            .def_readwrite("k", &Clustering::k, "Number of centroids")
            .def_readwrite(
                    "niter",
                    &Clustering::niter,
                    "Number of clustering iterations")
            .def_readwrite(
                    "nredo",
                    &Clustering::nredo,
                    "Number of times to redo clustering")
            .def_readwrite("verbose", &Clustering::verbose, "Verbose output")
            .def_readwrite(
                    "spherical",
                    &Clustering::spherical,
                    "L2-normalize centroids")
            .def_readwrite(
                    "int_centroids",
                    &Clustering::int_centroids,
                    "Round centroids to integers")
            .def_readwrite(
                    "update_index",
                    &Clustering::update_index,
                    "Re-train index each iteration")
            .def_readwrite(
                    "frozen_centroids",
                    &Clustering::frozen_centroids,
                    "Don't update input centroids")
            .def_readwrite(
                    "min_points_per_centroid",
                    &Clustering::min_points_per_centroid)
            .def_readwrite(
                    "max_points_per_centroid",
                    &Clustering::max_points_per_centroid)
            .def_readwrite("seed", &Clustering::seed, "Random seed")
            .def_readwrite("decode_block_size", &Clustering::decode_block_size)
            .def_readwrite(
                    "check_input_data_for_NaNs",
                    &Clustering::check_input_data_for_NaNs)
            .def_readwrite(
                    "use_faster_subsampling",
                    &Clustering::use_faster_subsampling)
            .def_readwrite(
                    "init_method",
                    &Clustering::init_method,
                    "Centroid initialization method")
            .def_readwrite(
                    "afkmc2_chain_length", &Clustering::afkmc2_chain_length)
            .def_readwrite(
                    "early_stop_threshold",
                    &Clustering::early_stop_threshold,
                    "Early stop threshold (0 = disabled)")
            .def_property(
                    "centroids",
                    [](Clustering& clus) {
                        const auto rows = clus.d == 0
                                ? py::ssize_t{0}
                                : static_cast<py::ssize_t>(
                                          clus.centroids.size() / clus.d);
                        const auto cols = static_cast<py::ssize_t>(clus.d);
                        if (rows == 0) {
                            return py::array_t<float>({rows, cols});
                        }
                        return py::array_t<float>(
                                {rows, cols},
                                {static_cast<py::ssize_t>(
                                         sizeof(float) * clus.d),
                                 static_cast<py::ssize_t>(sizeof(float))},
                                clus.centroids.data(),
                                py::cast(&clus));
                    },
                    [](Clustering& clus,
                       py::array_t<
                               float,
                               py::array::c_style | py::array::forcecast>
                               value) {
                        auto buf = value.request();
                        if (buf.ndim != 2 ||
                            buf.shape[1] != static_cast<ssize_t>(clus.d)) {
                            throw std::invalid_argument(
                                    "centroids must be 2D with shape (m, d)");
                        }
                        if (buf.shape[0] < 0 ||
                            static_cast<size_t>(buf.shape[0]) > clus.k) {
                            throw std::invalid_argument(
                                    "centroids row count must be in [0, k]");
                        }
                        const size_t total = static_cast<size_t>(buf.shape[0]) *
                                static_cast<size_t>(clus.d);
                        const float* src = static_cast<const float*>(buf.ptr);
                        clus.centroids.assign(src, src + total);
                    },
                    "Centroid vectors (m x d), where m <= k")
            .def_readonly(
                    "iteration_stats",
                    &Clustering::iteration_stats,
                    "Stats for each iteration")
            .def(
                    "train",
                    [](Clustering&                            clus,
                       py::array_t<float, py::array::c_style> x,
                       Index&                                 index,
                       py::object                             weights) {
                        auto buf = x.request();
                        if (buf.ndim != 2 ||
                            buf.shape[1] != static_cast<ssize_t>(clus.d)) {
                            throw std::invalid_argument(
                                    "Input array must be 2D with shape (n, d)");
                        }

                        const float* weights_ptr = nullptr;
                        if (!weights.is_none()) {
                            auto weights_arr = py::cast<
                                    py::array_t<float, py::array::c_style>>(
                                    weights);
                            auto weights_buf = weights_arr.request();
                            if (weights_buf.ndim != 1 ||
                                weights_buf.shape[0] != buf.shape[0]) {
                                throw std::invalid_argument(
                                        "Weights must be 1D with shape (n,)");
                            }
                            weights_ptr =
                                    static_cast<const float*>(weights_buf.ptr);
                        }

                        clus.train(
                                buf.shape[0],
                                static_cast<const float*>(buf.ptr),
                                index,
                                weights_ptr);
                    },
                    py::arg("x"),
                    py::arg("index"),
                    py::arg("weights") = py::none(),
                    "Run k-means clustering")
            .def("post_process_centroids",
                 &Clustering::post_process_centroids,
                 "Post-process centroids (normalize/round)");

    // ========================================================================
    // ClusteringParameters (standalone)
    // ========================================================================
    py::class_<ClusteringParameters>(m, "ClusteringParameters")
            .def(py::init<>())
            .def_readwrite(
                    "niter",
                    &ClusteringParameters::niter,
                    "Number of clustering iterations")
            .def_readwrite(
                    "nredo",
                    &ClusteringParameters::nredo,
                    "Number of times to redo clustering")
            .def_readwrite(
                    "verbose", &ClusteringParameters::verbose, "Verbose output")
            .def_readwrite(
                    "spherical",
                    &ClusteringParameters::spherical,
                    "L2-normalize centroids")
            .def_readwrite(
                    "int_centroids",
                    &ClusteringParameters::int_centroids,
                    "Round centroids to integers")
            .def_readwrite(
                    "update_index",
                    &ClusteringParameters::update_index,
                    "Re-train index each iteration")
            .def_readwrite(
                    "frozen_centroids",
                    &ClusteringParameters::frozen_centroids,
                    "Don't update input centroids")
            .def_readwrite(
                    "min_points_per_centroid",
                    &ClusteringParameters::min_points_per_centroid)
            .def_readwrite(
                    "max_points_per_centroid",
                    &ClusteringParameters::max_points_per_centroid)
            .def_readwrite("seed", &ClusteringParameters::seed, "Random seed")
            .def_readwrite(
                    "decode_block_size",
                    &ClusteringParameters::decode_block_size)
            .def_readwrite(
                    "check_input_data_for_NaNs",
                    &ClusteringParameters::check_input_data_for_NaNs)
            .def_readwrite(
                    "use_faster_subsampling",
                    &ClusteringParameters::use_faster_subsampling)
            .def_readwrite(
                    "init_method",
                    &ClusteringParameters::init_method,
                    "Centroid initialization method")
            .def_readwrite(
                    "afkmc2_chain_length",
                    &ClusteringParameters::afkmc2_chain_length)
            .def_readwrite(
                    "early_stop_threshold",
                    &ClusteringParameters::early_stop_threshold,
                    "Early stop threshold (0 = disabled)");

    // ========================================================================
    // ClusteringIterationStats
    // ========================================================================
    py::class_<ClusteringIterationStats>(m, "ClusteringIterationStats")
            .def(py::init<>())
            .def_readonly(
                    "obj", &ClusteringIterationStats::obj, "Objective value")
            .def_readonly(
                    "time",
                    &ClusteringIterationStats::time,
                    "Time for iteration (seconds)")
            .def_readonly(
                    "time_search",
                    &ClusteringIterationStats::time_search,
                    "Time for search (seconds)")
            .def_readonly(
                    "imbalance_factor",
                    &ClusteringIterationStats::imbalance_factor,
                    "Imbalance factor")
            .def_readonly(
                    "nsplit",
                    &ClusteringIterationStats::nsplit,
                    "Number of cluster splits");

    // ========================================================================
    // Convenience function
    // ========================================================================
    m.def(
            "kmeans_clustering",
            [](size_t                                 d,
               size_t                                 n,
               size_t                                 k,
               py::array_t<float, py::array::c_style> x) {
                auto buf = x.request();
                if (buf.ndim != 2 || buf.shape[1] != static_cast<ssize_t>(d)) {
                    throw std::invalid_argument(
                            "Input array must be 2D with shape (n, d)");
                }
                if (static_cast<size_t>(buf.shape[0]) != n) {
                    throw std::invalid_argument(
                            "n must match the number of rows in x");
                }

                auto  centroids = py::array_t<float>({k, d});
                float obj = kmeans_clustering(
                        d,
                        n,
                        k,
                        static_cast<const float*>(buf.ptr),
                        get_mut_ptr(centroids));

                return py::make_tuple(centroids, obj);
            },
            py::arg("d"),
            py::arg("n"),
            py::arg("k"),
            py::arg("x"),
            "Convenience function for k-means clustering. Returns (centroids, objective)");
}
