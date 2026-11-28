#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <cstdlib>
#include <string>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << #call << ": " << cudaGetErrorString(err) << '\n'; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

constexpr int N = 9;
constexpr int EMPTY = 0, X = 1, O = 2;

__host__ __device__ int winner(const int* b) {
    const int lines[8][3] = {
        {0,1,2}, {3,4,5}, {6,7,8},
        {0,3,6}, {1,4,7}, {2,5,8},
        {0,4,8}, {2,4,6}
    };
    for (int i = 0; i < 8; ++i) {
        int a = lines[i][0], c = lines[i][1], d = lines[i][2];
        if (b[a] != EMPTY && b[a] == b[c] && b[a] == b[d])
            return b[a];
    }
    return EMPTY;
}

__global__ void chooseMove(const int* board, int player, int* result) {
    __shared__ int sharedBoard[N];
    __shared__ int scores[N];
    int t = threadIdx.x;
    // This kernel is launched with exactly nine threads.
    sharedBoard[t] = board[t];
    __syncthreads();

    int score = -10000;
    if (sharedBoard[t] == EMPTY) {
        int trial[N];
        for (int i = 0; i < N; ++i) trial[i] = sharedBoard[i];
        int opponent = (player == X) ? O : X;
        trial[t] = player;
        if (winner(trial) == player) {
            score = 1000;
        } else {
            trial[t] = opponent;
            if (winner(trial) == opponent) score = 500;
            else if (t == 4) score = 50;
            else if (t == 0 || t == 2 || t == 6 || t == 8) score = 30;
            else score = 10;
        }
    }
    scores[t] = score;
    __syncthreads();

    // One thread selects the highest-scoring legal move.
    // X prefers lower indices; O prefers higher indices in a tie.
    if (t == 0) {
        int best = -1, bestScore = -10000;
        for (int i = 0; i < N; ++i) {
            if (scores[i] > bestScore ||
                (scores[i] == bestScore && scores[i] > -10000 && player == O)) {
                best = i;
                bestScore = scores[i];
            }
        }
        *result = best;
    }
}

char symbol(int v) { return v == X ? 'X' : v == O ? 'O' : '.'; }

void printBoard(const int* board) {
    for (int r = 0; r < 3; ++r) {
        std::cout << ' ' << symbol(board[3*r]) << " | "
                  << symbol(board[3*r+1]) << " | "
                  << symbol(board[3*r+2]) << '\n';
        if (r < 2) std::cout << "---+---+---\n";
    }
    std::cout << '\n';
}

std::string boardString(const int* board) {
    std::string s;
    for (int i = 0; i < N; ++i) s += symbol(board[i]);
    return s;
}

struct Competitor {
    int device;
    int* d_board = nullptr;
    int* d_move = nullptr;
};

void setup(Competitor& c) {
    CUDA_CHECK(cudaSetDevice(c.device));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&c.d_board), N*sizeof(int)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&c.d_move), sizeof(int)));
}

void cleanup(Competitor& c) {
    CUDA_CHECK(cudaSetDevice(c.device));
    CUDA_CHECK(cudaFree(c.d_board));
    CUDA_CHECK(cudaFree(c.d_move));
}

int main(int argc, char** argv) {
    bool forceSingle = argc == 2 && std::string(argv[1]) == "--single";
    if (argc > 1 && !forceSingle) {
        std::cerr << "Usage: " << argv[0] << " [--single]\n";
        return EXIT_FAILURE;
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::cerr << "No CUDA GPU found. Enable a GPU runtime.\n";
        return EXIT_FAILURE;
    }
    bool dual = count >= 2 && !forceSingle;
    Competitor players[2] = {{0}, {dual ? 1 : 0}};
    std::cout << "CUDA devices detected: " << count << '\n';
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        std::cout << "GPU " << i << ": " << prop.name << '\n';
    }
    std::cout << "Mode: " << (dual ? "DUAL GPU" : "SINGLE GPU FALLBACK") << '\n';
    for (auto& p : players) setup(p);

    int board[N] = {};
    std::ofstream csv("game_history.csv");
    if (!csv) { std::cerr << "Cannot create CSV\n"; return EXIT_FAILURE; }
    csv << "turn,player,gpu,position,elapsed_ms,board\n";
    csv << "0,-,-1,0,0," << boardString(board) << '\n';
    std::cout << "\nInitial board:\n";
    printBoard(board);
    int result = EMPTY;
    double totalMs = 0.0;
    for (int turn = 1; turn <= N; ++turn) {
        int player = (turn % 2) ? X : O;
        Competitor& c = players[player - 1];
        int move = -1;
        auto start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaSetDevice(c.device));
        CUDA_CHECK(cudaMemcpy(c.d_board, board, N*sizeof(int), cudaMemcpyHostToDevice));
        chooseMove<<<1, N>>>(c.d_board, player, c.d_move);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&move, c.d_move, sizeof(int), cudaMemcpyDeviceToHost));
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end-start).count();
        totalMs += ms;
        if (move < 0 || move >= N || board[move] != EMPTY) {
            std::cerr << "Invalid GPU move\n";
            for (auto& p : players) cleanup(p);
            return EXIT_FAILURE;
        }
        board[move] = player;
        std::cout << "Turn " << turn << " | Player " << symbol(player)
                  << " | GPU " << c.device << " | Position " << move+1
                  << " | " << std::fixed << std::setprecision(3) << ms << " ms\n";
        printBoard(board);
        csv << turn << ',' << symbol(player) << ',' << c.device << ','
            << move+1 << ',' << ms << ',' << boardString(board) << '\n';
        result = winner(board);
        if (result != EMPTY) break;
    }
    std::cout << "Final result: ";
    if (result == EMPTY) std::cout << "Draw\n";
    else std::cout << "Player " << symbol(result) << " wins\n";
    std::cout << "Total move processing time: " << totalMs << " ms\n";
    std::cout << "Game history saved to game_history.csv\n";
    for (auto& p : players) cleanup(p);
    return EXIT_SUCCESS;
}
