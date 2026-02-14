#include <mpi.h>
#include <iostream>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

void generate_matrix(int8_t* matrix, int n, int seed) {
    srand(seed);
    for (int i = 0; i < n * n; i++) {
        matrix[i] = rand() % 5;
    }
}

void sequential_matrix_multiply(const int8_t* A, const int8_t* B, int32_t* C, int n) {
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            int32_t a_ik = static_cast<int32_t>(A[i * n + k]);
            if (a_ik != 0) {
                for (int j = 0; j < n; j++) {
                    C[i * n + j] += a_ik * static_cast<int32_t>(B[k * n + j]);
                }
            }
        }
    }
}

void block_multiply(const int8_t* A_block, const int8_t* B_block, int32_t* C_block, int block_size) {
    for (int i = 0; i < block_size; i++) {
        for (int k = 0; k < block_size; k++) {
            int32_t a_val = static_cast<int32_t>(A_block[i * block_size + k]);
            if (a_val != 0) {
                for (int j = 0; j < block_size; j++) {
                    C_block[i * block_size + j] += a_val * static_cast<int32_t>(B_block[k * block_size + j]);
                }
            }
        }
    }
}

bool verify_result(const int32_t* result, const int32_t* expected, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (result[i * n + j] != expected[i * n + j]) {
                std::cerr << "Verification failed at [" << i << "," << j << "]: expected " 
                          << expected[i * n + j] << ", got " << result[i * n + j] << std::endl;
                return false;
            }
        }
    }
    return true;
}

void print_matrix(const int32_t* matrix, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            std::cout << matrix[i * n + j] << " ";
        }
        std::cout << "\n";
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    bool interactive = false;
    int n_from_input = 1000;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-i") == 0) {
            interactive = true;
        }
    }

    if (interactive && rank == 0) {
        std::cout << "Enter matrix size (n): ";
        std::cin >> n_from_input;
        if (n_from_input <= 0) {
            std::cerr << "Invalid matrix size!" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    int original_n = 1000;
    if (argc > 1 && std::strcmp(argv[1], "-i") != 0) {
        original_n = atoi(argv[1]);
    } else if (interactive && rank == 0) {
        original_n = n_from_input;
    }
    MPI_Bcast(&original_n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int q = static_cast<int>(sqrt(size));
    if (q * q != size) {
        if (rank == 0) {
            std::cerr << "Number of processes must be a perfect square!" << std::endl;
            std::cerr << "Current size: " << size << std::endl;
        }
        MPI_Finalize();
        return 1;
    }
    int padded_n = original_n;
    if (padded_n % q != 0) {
        padded_n = ((padded_n + q - 1) / q) * q;
    }
    int block_size = padded_n / q;
    int8_t* A_global = nullptr;
    int8_t* B_global = nullptr;
    int32_t* C_global_seq = nullptr;
    int32_t* C_global_par = nullptr;
    
    if (rank == 0) {
        A_global = new int8_t[original_n * original_n]();
        B_global = new int8_t[original_n * original_n]();
        C_global_seq = new int32_t[original_n * original_n]();
        C_global_par = new int32_t[original_n * original_n]();
        
        if (interactive) {
            std::cout << "Enter matrix A (row by row, " << original_n << "x" << original_n << "):\n";
            for (int i = 0; i < original_n; ++i) {
                for (int j = 0; j < original_n; ++j) {
                    int val;
                    std::cin >> val;
                    A_global[i * original_n + j] = static_cast<int8_t>(val);
                }
            }
            std::cout << "Enter matrix B (row by row, " << original_n << "x" << original_n << "):\n";
            for (int i = 0; i < original_n; ++i) {
                for (int j = 0; j < original_n; ++j) {
                    int val;
                    std::cin >> val;
                    B_global[i * original_n + j] = static_cast<int8_t>(val);
                }
            }
        } else {
            generate_matrix(A_global, original_n, 42);
            generate_matrix(B_global, original_n, 43);
        }
        
        std::cout << "Original matrix size: " << original_n << "x" << original_n << std::endl;
        std::cout << "Padded matrix size: " << padded_n << "x" << padded_n << std::endl;
        std::cout << "Processor grid: " << q << "x" << q << std::endl;
    }
    int dims[2] = {q, q};
    int periods[2] = {1, 1};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);
    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int row = coords[0];
    int col = coords[1];
    int8_t* A_block = new int8_t[block_size * block_size]();
    int8_t* B_block = new int8_t[block_size * block_size]();
    int32_t* C_block = new int32_t[block_size * block_size]();
    if (rank == 0) {
        int8_t* A_padded = new int8_t[padded_n * padded_n]();
        int8_t* B_padded = new int8_t[padded_n * padded_n]();
        for (int i = 0; i < original_n; i++) {
            for (int j = 0; j < original_n; j++) {
                A_padded[i * padded_n + j] = A_global[i * original_n + j];
                B_padded[i * padded_n + j] = B_global[i * original_n + j];
            }
        }
        for (int i = 0; i < q; i++) {
            for (int j = 0; j < q; j++) {
                int dest_rank;
                int dest_coords[2] = {i, j};
                MPI_Cart_rank(cart_comm, dest_coords, &dest_rank);
                
                int8_t* send_buf_A = new int8_t[block_size * block_size];
                int8_t* send_buf_B = new int8_t[block_size * block_size];
                
                int src_col_A = (j + i) % q;
                int src_row_B = (i + j) % q;
                
                for (int bi = 0; bi < block_size; bi++) {
                    for (int bj = 0; bj < block_size; bj++) {
                        int global_i = i * block_size + bi;
                        int global_j = src_col_A * block_size + bj;
                        send_buf_A[bi * block_size + bj] = (global_i < padded_n && global_j < padded_n) ? 
                            A_padded[global_i * padded_n + global_j] : 0;
                        
                        global_i = src_row_B * block_size + bi;
                        global_j = j * block_size + bj;
                        send_buf_B[bi * block_size + bj] = (global_i < padded_n && global_j < padded_n) ? 
                            B_padded[global_i * padded_n + global_j] : 0;
                    }
                }
                
                if (dest_rank == 0) {
                    std::memcpy(A_block, send_buf_A, block_size * block_size * sizeof(int8_t));
                    std::memcpy(B_block, send_buf_B, block_size * block_size * sizeof(int8_t));
                } else {
                    MPI_Send(send_buf_A, block_size * block_size, MPI_INT8_T, dest_rank, 0, cart_comm);
                    MPI_Send(send_buf_B, block_size * block_size, MPI_INT8_T, dest_rank, 1, cart_comm);
                }
                
                delete[] send_buf_A;
                delete[] send_buf_B;
            }
        }
        
        delete[] A_padded;
        delete[] B_padded;
    } else {
        MPI_Recv(A_block, block_size * block_size, MPI_INT8_T, 0, 0, cart_comm, MPI_STATUS_IGNORE);
        MPI_Recv(B_block, block_size * block_size, MPI_INT8_T, 0, 1, cart_comm, MPI_STATUS_IGNORE);
    }
    double start_time = MPI_Wtime();
    int8_t* recv_buffer_A = new int8_t[block_size * block_size];
    int8_t* recv_buffer_B = new int8_t[block_size * block_size];
    int left_rank, right_rank;
    int top_rank, bottom_rank;
    MPI_Cart_shift(cart_comm, 1, 1, &left_rank, &right_rank);
    MPI_Cart_shift(cart_comm, 0, 1, &top_rank, &bottom_rank);
    for (int step = 0; step < q; step++) {
        block_multiply(A_block, B_block, C_block, block_size);
        if (step < q - 1) {
            MPI_Request req_A;
            MPI_Irecv(recv_buffer_A, block_size * block_size, MPI_INT8_T, left_rank, 2, cart_comm, &req_A);
            MPI_Send(A_block, block_size * block_size, MPI_INT8_T, right_rank, 2, cart_comm);
            MPI_Wait(&req_A, MPI_STATUS_IGNORE);
            std::memcpy(A_block, recv_buffer_A, block_size * block_size * sizeof(int8_t));
            
            MPI_Request req_B;
            MPI_Irecv(recv_buffer_B, block_size * block_size, MPI_INT8_T, top_rank, 3, cart_comm, &req_B);
            MPI_Send(B_block, block_size * block_size, MPI_INT8_T, bottom_rank, 3, cart_comm);
            MPI_Wait(&req_B, MPI_STATUS_IGNORE);
            std::memcpy(B_block, recv_buffer_B, block_size * block_size * sizeof(int8_t));
        }
    }
    
    delete[] recv_buffer_A;
    delete[] recv_buffer_B;
    
    double end_time = MPI_Wtime();
    double duration_ms = (end_time - start_time) * 1000.0;
    
    double max_duration;
    MPI_Reduce(&duration_ms, &max_duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    
    if (rank == 0) {
        std::cout << "Parallel Cannon algorithm time: " << max_duration << " ms" << std::endl;
    }
    
    int32_t* C_padded = nullptr;
    if (rank == 0) {
        C_padded = new int32_t[padded_n * padded_n]();
    }
    
    for (int i = 0; i < q; i++) {
        for (int j = 0; j < q; j++) {
            int src_rank;
            int src_coords[2] = {i, j};
            MPI_Cart_rank(cart_comm, src_coords, &src_rank);
            
            if (src_rank == 0 && rank == 0) {
                for (int bi = 0; bi < block_size; bi++) {
                    for (int bj = 0; bj < block_size; bj++) {
                        int global_i = i * block_size + bi;
                        int global_j = j * block_size + bj;
                        if (global_i < padded_n && global_j < padded_n) {
                            C_padded[global_i * padded_n + global_j] = C_block[bi * block_size + bj];
                        }
                    }
                }
            } else if (rank == 0) {
                int32_t* recv_buf = new int32_t[block_size * block_size];
                MPI_Recv(recv_buf, block_size * block_size, MPI_INT32_T, src_rank, 4, cart_comm, MPI_STATUS_IGNORE);
                for (int bi = 0; bi < block_size; bi++) {
                    for (int bj = 0; bj < block_size; bj++) {
                        int global_i = i * block_size + bi;
                        int global_j = j * block_size + bj;
                        if (global_i < padded_n && global_j < padded_n) {
                            C_padded[global_i * padded_n + global_j] = recv_buf[bi * block_size + bj];
                        }
                    }
                }
                delete[] recv_buf;
            } else if (rank == src_rank) {
                MPI_Send(C_block, block_size * block_size, MPI_INT32_T, 0, 4, cart_comm);
            }
        }
    }
    
    if (rank == 0) {
        for (int i = 0; i < original_n; i++) {
            for (int j = 0; j < original_n; j++) {
                C_global_par[i * original_n + j] = C_padded[i * padded_n + j];
            }
        }
        
        // double seq_start = MPI_Wtime();
        // sequential_matrix_multiply(A_global, B_global, C_global_seq, original_n);
        // double seq_end = MPI_Wtime();
        // double seq_duration = (seq_end - seq_start) * 1000.0;
        // std::cout << "Sequential multiplication time: " << seq_duration << " ms" << std::endl;
        
        // bool is_correct = verify_result(C_global_par, C_global_seq, original_n);
        // std::cout << "Result verification: " << (is_correct ? "PASSED" : "FAILED") << std::endl;
        
        // Вывод результата, только если размер небольшой
        if (original_n <= 20) {
            std::cout << "Result matrix C = A * B:\n";
            print_matrix(C_global_par, original_n);
        }

        delete[] A_global;
        delete[] B_global;
        delete[] C_global_seq;
        delete[] C_global_par;
        delete[] C_padded;
    }
    
    delete[] A_block;
    delete[] B_block;
    delete[] C_block;
    
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}