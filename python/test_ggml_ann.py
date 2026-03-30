import numpy as np

from gann_tools.runtime import import_ggml_ann


ggml_ann = import_ggml_ann()


def main():
    print("=== ggml_ann Python Bindings Test ===")

    d = 64
    nb = 1000
    nq = 5
    k = 4

    print(f"Initializing IndexFlatL2 with d={d}")
    index = ggml_ann.IndexFlatL2(d)

    print(f"Index properties: metric={index.metric_type}, is_trained={index.is_trained}, d={index.d}")

    np.random.seed(42)
    xb = np.random.rand(nb, d).astype(np.float32)
    xq = np.random.rand(nq, d).astype(np.float32)

    print(f"Adding {nb} vectors to the index...")
    index.add(xb)
    print(f"Index size: ntotal={index.ntotal}")

    rec = index.reconstruct(10)
    assert np.allclose(xb[10], rec), "Reconstruction failed"
    print("Reconstruction check passed!")

    print(f"Searching for {nq} queries, k={k}...")
    distances, labels = index.search(xq, k)

    print("\nResults:")
    for query_idx in range(nq):
        print(f"Query {query_idx}:")
        for rank in range(k):
            print(f"  #{rank + 1}: id={labels[query_idx, rank]:>4}, distance={distances[query_idx, rank]:.4f}")

    print("\nTest passed successfully!")


if __name__ == "__main__":
    main()
