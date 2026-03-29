import sys
import os

# Ensure the library can be found when running from the build/python directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../build/python")))
sys.path.append(os.getcwd())

try:
    import ggml_ann
except ImportError as e:
    print(f"Failed to import ggml_ann. Make sure it is compiled in the current directory: {e}")
    sys.exit(1)

import numpy as np

def main():
    print("=== ggml_ann Python Bindings Test ===")
    
    d = 64
    nb = 1000
    nq = 5
    k = 4
    
    print(f"Initializing IndexFlatL2 with d={d}")
    index = ggml_ann.IndexFlatL2(d)
    
    print(f"Index properties: metric={index.metric_type}, is_trained={index.is_trained}, d={index.d}")
    
    # Generate random database
    np.random.seed(42)
    xb = np.random.rand(nb, d).astype(np.float32)
    xq = np.random.rand(nq, d).astype(np.float32)
    
    # Add vectors
    print(f"Adding {nb} vectors to the index...")
    index.add(xb)
    print(f"Index size: ntotal={index.ntotal}")
    
    # Validate reconstruct
    rec = index.reconstruct(10)
    assert np.allclose(xb[10], rec), "Reconstruction failed"
    print("Reconstruction check passed!")
    
    # Search
    print(f"Searching for {nq} queries, k={k}...")
    D, I = index.search(xq, k)
    
    print("\nResults:")
    for i in range(nq):
        print(f"Query {i}:")
        for j in range(k):
            print(f"  #{j+1}: id={I[i, j]:>4}, distance={D[i, j]:.4f}")
            
    print("\nTest passed successfully!")

if __name__ == "__main__":
    main()
