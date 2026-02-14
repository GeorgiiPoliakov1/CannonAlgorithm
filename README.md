# CannonAlgorithm

The implementation of Cannon's algorithm for parallel matrix multiplication is presented in the file `CannonAlgorithm.cpp`. This algorithm is designed for distributed memory systems using MPI (Message Passing Interface).

## Algorithm Overview

Cannon's algorithm is a classic algorithm for matrix multiplication on distributed memory architectures. It efficiently distributes the computation across a 2D processor grid, with each process holding a block of matrices A and B.

Key features:
- **2D processor grid** - processes are arranged in a √p × √p grid
- **Block distribution** - matrices are divided into blocks of equal size
- **Systematic shifts** - blocks are shifted left and up during computation
- **Local multiplication** - each process multiplies its current blocks
- **Result aggregation** - final result is collected from all processes

## Performance Analysis

### Execution Time for Large Matrices

![Execution time for 10000x10000 matrices](10000x10000.png)

*Figure 1: Execution time of Cannon's algorithm for 10000×10000 matrices with varying numbers of processes. The graph demonstrates the scaling behavior and parallel efficiency.*

### Speedup Analysis

![Speedup for various matrix sizes](speedup.png)

*Figure 2: Speedup achieved by Cannon's algorithm for different matrix sizes. Speedup is calculated as T_sequential / T_parallel.*

## Requirements

The program requires the following libraries and tools:
- **MPI** (Message Passing Interface) - for parallel communication
  - OpenMPI or MPICH implementation
- **C++ compiler** with C++11 support (or later)
- Standard C++ libraries
