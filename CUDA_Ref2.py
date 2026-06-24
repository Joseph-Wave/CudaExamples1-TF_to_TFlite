
from numba import cuda, float32

import numpy as np
import time
import math

# TEST KERNEL

def matrixTest (A, B, C, offset) :

    activation = lambda a: a * 2.0

    for i in range(A.shape[0]) :
        summ = 0
        for j in range(B.shape[0]) :
            summ += A[i,j] * B[j]
        C[i] = activation(summ) + offset

# --------------------------------------------

gpu = cuda.get_current_device()

TPB = gpu.WARP_SIZE

@cuda.jit#(debug=True)
def fast_matrixTest(A, B, C, offset):

    fast_activation = lambda a: a * 2.0

    sA = cuda.shared.array(shape=(TPB, TPB), dtype=float32)
    sB = cuda.shared.array(shape=(TPB), dtype=float32)

    x, y = cuda.grid(2)
    
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y

    summ = 0.
    for i in range(int(A.shape[1] / TPB)): # 32 / 16
        
        sA[tx, ty] = A[x, ty + i * TPB]
        sB[ty] = B[ty + i * TPB]

        cuda.syncthreads()

        for j in range(TPB):
            summ += sA[tx, j] * sB[j]

        cuda.syncthreads()

    C[y] = fast_activation(summ) + offset

# TEST DATA: NO CUDA

A = np.full((960,960),1, np.float32)
B = np.full(960     ,2, np.float32)
C = np.full(960     ,0, np.float32)

print(A.sum(), B.sum(), C.sum())
t1 = time.time()

for _ in range(1000) :
    matrixTest(A, B, C, 0)

t2 = time.time()
print(A.sum(), B.sum(), C.sum())
print(t2-t1)


# TEST DATA: CUDA

A = np.full((960,960),1, np.float32)
B = np.full(960     ,2, np.float32)
C = cuda.pinned_array(960, dtype=np.float32)

t3 = time.time()
print(A.sum(), B.sum(), C.sum())

stream = cuda.stream()

A_global_mem = cuda.to_device(A, stream=stream)
B_global_mem = cuda.to_device(B, stream=stream)
C_global_mem = cuda.device_array(960, stream=stream)

# Configure the blocks
threadsperblock = (TPB,TPB)
blockspergrid_x = int(math.ceil(A.shape[0] / threadsperblock[1]))
blockspergrid_y = int(math.ceil(B.shape[0] / threadsperblock[0]))
blockspergrid = (blockspergrid_x, blockspergrid_y)

stream.synchronize()
for i in range(1000) :
    fast_matrixTest[blockspergrid, threadsperblock](A_global_mem, B_global_mem, C_global_mem, 0)

C = C_global_mem.copy_to_host(stream=stream)

stream.synchronize()
cuda.defer_cleanup()


t4 = time.time()

print(A.sum(), B.sum(), C.sum())

print(t4-t3)