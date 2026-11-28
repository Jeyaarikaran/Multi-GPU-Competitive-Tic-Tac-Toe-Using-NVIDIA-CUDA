# Multi-GPU Competitive Tic-Tac-Toe Using NVIDIA CUDA

![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)
![GPU](https://img.shields.io/badge/Tested%20GPU-Tesla%20T4-76B900)
![Result](https://img.shields.io/badge/Recorded%20result-Draw-blue)

A CUDA C++ implementation of a competitive, turn-based Tic-Tac-Toe game in which two GPU-based competitors independently evaluate legal moves. The CPU coordinates the game, while CUDA kernels evaluate candidate positions in parallel using shared memory and block-level synchronization. The program automatically selects a dual-GPU configuration when two or more CUDA devices are available and otherwise runs both competitors on one device.

**Recorded execution:** Google Colab, one NVIDIA Tesla T4, nine legal moves, final result **Draw**. The two-physical-GPU path is implemented in the source but has not been demonstrated on two physical devices in the supplied results.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Game Rules and Board Representation](#game-rules-and-board-representation)
- [GPU Move Selection Algorithm](#gpu-move-selection-algorithm)
- [CUDA Programming Concepts](#cuda-programming-concepts)
- [Implementation Details](#implementation-details)
- [Repository Structure](#repository-structure)
- [Software and Hardware Requirements](#software-and-hardware-requirements)
- [Run in Google Colab](#run-in-google-colab)
- [Run Locally](#run-locally)
- [Actual Execution Results](#actual-execution-results)
- [Game Visualization](#game-visualization)
- [Performance Analysis](#performance-analysis)
- [Validation and Testing](#validation-and-testing)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Conclusion](#conclusion)
- [References](#references)

## Project Overview

This project explores how NVIDIA CUDA can be used for game decision-making and multi-device coordination. Two automated players, X and O, compete on a 3 × 3 board. At each turn, a CUDA kernel evaluates the nine possible positions and selects a legal move based on immediate winning opportunities, defensive moves and positional preferences.

The host maintains the authoritative game board, transfers the current state to the active player's GPU, receives its chosen move, validates that move and updates the board. The game ends when a player completes a winning line or all nine cells are occupied without a winner.

The project is designed around the learning objectives of the **Competing GPUs** peer-graded assignment, with a focus on explaining the design, move-selection code and observable game state. It demonstrates GPU programming concepts rather than claiming a speed advantage for such a small workload.

## Objectives

- Implement two automated competitors using CUDA C++.
- Evaluate candidate moves in parallel using GPU threads.
- Demonstrate shared memory, synchronization and host/device communication.
- Coordinate alternating turns across two CUDA devices when available.
- Support a single-GPU fallback for restricted laboratory environments.
- Record game history, legal moves and observed processing times.
- Visualize the actual game history using Python, Pandas and Matplotlib.

## Features

| Feature | Implementation |
| --- | --- |
| GPU competitors | Player X and Player O use the same CUDA kernel with different tie-breaking rules. |
| Device detection | `cudaGetDeviceCount()` and `cudaGetDeviceProperties()` |
| Dual-GPU mode | X on device 0, O on device 1 when at least two devices are available. |
| Single-GPU mode | Both competitors use device 0 with separate allocated buffers. |
| Parallel evaluation | One CUDA block with nine threads, one per board position. |
| Shared memory | Board snapshot and candidate scores stored in block-local shared arrays. |
| Move strategy | Immediate win, immediate block, center, corner and edge preferences. |
| Error handling | CUDA API error checks, kernel launch checks and host-side legal-move validation. |
| Visualization | Terminal board output and a generated PNG of the initial state and every move. |
| Data export | CSV game history and notebook-generated text log. |
| Timing | Host-observed move processing time measured using `std::chrono`. |

## System Architecture

```mermaid
flowchart TD
    A[Start game] --> B[Detect CUDA devices and allocate buffers]
    B --> C[Initialize host board]
    C --> D[Select current player and CUDA device]
    D --> E[Copy board from host to selected device]
    E --> F[Launch chooseMove with 1 block and 9 threads]
    F --> G[Score positions using shared memory and synchronization]
    G --> H[Thread 0 selects highest-scoring legal move]
    H --> I[Copy selected move back to CPU]
    I --> J[Validate move and update board]
    J --> K[Print board and record CSV history]
    K --> L{Win or full board?}
    L -- No --> D
    L -- Yes --> M[Print result and release device memory]
```

### Device assignment

| Configuration | Player X | Player O | Evidence |
| --- | --- | --- | --- |
| Dual GPU | GPU 0 | GPU 1 | Implemented; physical dual-GPU execution not yet verified. |
| Single GPU | GPU 0 | GPU 0 | Recorded Colab execution on Tesla T4. |
| Forced single GPU | GPU 0 | GPU 0 | Supported through `--single`; separate execution evidence not supplied. |

Both configurations use the CPU as the turn coordinator. There are no concurrent GPU turns, peer-to-peer transfers or inter-process lock files. Separate device buffers are allocated for the two competitors even if they share the same physical device.

```cpp
bool dual = count >= 2 && !forceSingle;
Competitor players[2] = {{0}, {dual ? 1 : 0}};
```

## Game Rules and Board Representation

- X starts the game; O plays next, alternating until termination.
- A player can only occupy an empty cell.
- Three matching symbols in any row, column or diagonal result in a win.
- A full board with no winning line results in a draw.

The board is a one-dimensional array containing nine integer values in row-major order. The program uses `0` for an empty cell, `1` for X and `2` for O. Displayed positions are one-based, while C++ array indices are zero-based.

```text
Displayed positions       Array indices
 1 | 2 | 3                 0 | 1 | 2
---+---+---               ---+---+---
 4 | 5 | 6                 3 | 4 | 5
---+---+---               ---+---+---
 7 | 8 | 9                 6 | 7 | 8
```

The `winner()` function checks eight possible winning combinations: three rows, three columns and two diagonals. It is declared `__host__ __device__` so that both the host and device can use the same winning-condition logic.

## GPU Move Selection Algorithm

The `chooseMove()` kernel assigns one thread to each of the nine cells. Each thread checks its candidate position and calculates a score using the following priority rules.

| Priority | Candidate condition | Score |
| --- | --- | ---: |
| 1 | Playing here wins the game immediately | 1000 |
| 2 | Playing here blocks an immediate opponent win | 500 |
| 3 | Center position | 50 |
| 4 | Corner position | 30 |
| 5 | Edge position | 10 |
| Invalid | Occupied position | -10000 |

### Algorithm steps

1. Each thread copies one board value into shared memory.
2. All threads synchronize so that each sees the complete board.
3. Each thread evaluates its candidate independently using a private trial board.
4. Occupied positions receive the invalid score; legal positions are evaluated for wins, blocks and positional preference.
5. Each thread writes its score into the shared score array.
6. A second synchronization ensures all scores are available.
7. Thread 0 scans the scores and writes the index of the best legal move to device memory.
8. The CPU copies the selected index back, validates it and updates the host board.

### Tie-breaking strategies

Both players use the same scoring system. If multiple legal cells share the highest score, X selects the lowest array index and O selects the highest array index. This produces deterministic decisions for a given board and player. It is a tactical heuristic, not a minimax search or a guarantee of optimal play.

### Example: Defensive move in the recorded game

Before turn 5, O occupies positions 7 and 9. X must occupy position 8 to prevent O completing the bottom row. The GPU assigns that blocking move a score of 500, which outranks ordinary positional preferences.

## CUDA Programming Concepts

| Concept | Role in this project |
| --- | --- |
| `__global__` | Defines the GPU kernel `chooseMove()`. |
| `__host__ __device__` | Allows `winner()` to run in host and device code. |
| `threadIdx.x` | Identifies the board position handled by each thread. |
| `__shared__` | Defines block-local board and score arrays. |
| `__syncthreads()` | Ensures data is available before dependent operations. |
| `cudaSetDevice()` | Selects the active player's CUDA device. |
| `cudaMalloc()` | Allocates global device memory for the board and move result. |
| `cudaMemcpy()` | Transfers board data to the GPU and selected move to the host. |
| `cudaGetLastError()` | Checks for a kernel launch error. |
| `cudaDeviceSynchronize()` | Waits for device work and checks completion status. |
| `cudaFree()` | Releases device allocations on the normal completion path. |

### Thread and memory organization

```cpp
chooseMove<<<1, N>>>(c.d_board, player, c.d_move);
```

`N` is fixed at 9. The kernel is designed for exactly nine threads and is not safe to launch with arbitrary block sizes without adding bounds checks and adjusting the synchronization logic.

```cpp
__shared__ int sharedBoard[N];
__shared__ int scores[N];
int t = threadIdx.x;
sharedBoard[t] = board[t];
__syncthreads();
```

Each thread has a private `trial[N]` array for testing hypothetical moves. The compiler determines the physical storage for this array. The two shared arrays occupy 72 bytes per block assuming four-byte integers. Each competitor allocates a nine-integer device board and a one-integer move result (40 bytes of explicit allocation per competitor, excluding runtime overhead).

Candidate evaluation is parallel; the final selection is a serial scan by thread 0. The small launch uses only nine logical threads of a hardware warp, so it is intended for clarity, not high GPU utilization.

## Implementation Details

The CUDA source is self-contained in `tic_tac_toe.cu`.

| Function or type | Responsibility |
| --- | --- |
| `winner()` | Checks all eight winning lines. |
| `chooseMove()` | GPU kernel for legal move scoring and best-move selection. |
| `symbol()` | Converts integer board values into printable symbols. |
| `printBoard()` | Prints the board in a readable terminal format. |
| `boardString()` | Serializes the board as a nine-character string. |
| `Competitor` | Stores the device ID and device buffer pointers. |
| `setup()` | Selects a device and allocates competitor buffers. |
| `cleanup()` | Selects a device and frees competitor buffers. |
| `main()` | Detects devices, coordinates turns, records data and reports the result. |
| `CUDA_CHECK` | Macro that prints CUDA errors and exits on failure. |

The host validates the returned index before modifying the board, rejecting out-of-range and occupied positions. The board is then checked for a winner. The loop runs for at most nine turns.

## Repository Structure

```text
Multi-GPU-Tic-Tac-Toe-CUDA/
├── README.md
├── Multi_GPU_Tic_Tac_Toe_CUDA.ipynb
├── tic_tac_toe.cu
├── game_history.csv
├── game_visualization.png
└── output.txt
```

| File | Description |
| --- | --- |
| `README.md` | Project architecture, execution instructions and recorded results. |
| `Multi_GPU_Tic_Tac_Toe_CUDA.ipynb` | Colab notebook with embedded CUDA source, compilation, execution, visualization and export cells. |
| `tic_tac_toe.cu` | CUDA C++ game implementation. |
| `game_history.csv` | Initial board plus each executed move, device, timing and board state. |
| `game_visualization.png` | Graphical visualization of the recorded game sequence. |
| `output.txt` | Exported console log of the recorded single-GPU run. |

The original uploaded notebook and source had `(1)` duplicate-download suffixes. The names above omit those suffixes for consistent repository paths. The project bundle uses the normalized names without changing the source or notebook contents.

## Software and Hardware Requirements

| Component | Requirement or recorded configuration |
| --- | --- |
| Language | CUDA C++ (C++17) |
| Compiler | NVIDIA CUDA compiler (`nvcc`) |
| Runtime | CUDA-capable GPU with compatible NVIDIA driver and toolkit |
| Recorded environment | Google Colab with NVIDIA Tesla T4 |
| Recorded driver | 580.82.07 |
| Recorded CUDA compiler | CUDA 13.0, V13.0.88 |
| Visualization | Python 3, Pandas, Matplotlib |
| Notebook platform | Google Colab or compatible GPU-enabled Jupyter environment |

One CUDA device is sufficient for the fallback mode. At least two visible CUDA devices are required to exercise the dual-GPU path.

## Run in Google Colab

### 1. Open the notebook

Visit [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select `Multi_GPU_Tic_Tac_Toe_CUDA.ipynb` from the repository. The notebook already embeds the CUDA source using `%%writefile`.

### 2. Enable GPU acceleration

Choose **Runtime → Change runtime type**, select a GPU hardware accelerator (T4 if available) and save the settings. GPU type and availability depend on the assigned runtime.

### 3. Verify CUDA

Run the first notebook cell:

```python
!nvidia-smi
!nvcc --version
```

The supplied executed notebook reports a Tesla T4 and CUDA compilation tools release 13.0.

### 4. Create and compile the CUDA file

Run the `%%writefile tic_tac_toe.cu` cell containing the complete implementation, then run:

```python
!nvcc -O2 -std=c++17 -arch=native tic_tac_toe.cu -o tic_tac_toe
```

If the toolkit does not support `-arch=native` and the assigned GPU is specifically a Tesla T4, use its compute capability 7.5 target:

```python
!nvcc -O2 -std=c++17 -arch=sm_75 tic_tac_toe.cu -o tic_tac_toe
```

### 5. Execute and export the console log

```python
import subprocess
from pathlib import Path

result = subprocess.run(
    ["./tic_tac_toe"],
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT
)
print(result.stdout)
Path("output.txt").write_text(result.stdout)
result.check_returncode()
```

The executable writes `game_history.csv` automatically. To force single-GPU mode, pass `--single` to the executable. Rerunning the game overwrites the CSV; preserve prior logs and CSVs separately if comparing runs.

### 6. Generate the game visualization

Run the existing Pandas and Matplotlib visualization cell. It reads the CSV, creates a 2 × 5 layout for up to ten board states, labels every turn and saves `game_visualization.png`.

### 7. Export the project results

Run the final notebook cell to package the four generated files into `cuda_tic_tac_toe_results.zip` and download them. Download the executed notebook separately using Colab's **File → Download → Download .ipynb** option.

## Run Locally

For a Linux terminal with a compatible NVIDIA driver and CUDA toolkit:

```bash
nvidia-smi
nvcc --version
nvcc -O2 -std=c++17 -arch=native tic_tac_toe.cu -o tic_tac_toe
./tic_tac_toe
```

To force a single GPU:

```bash
./tic_tac_toe --single
```

To capture the log while viewing it:

```bash
set -o pipefail
./tic_tac_toe | tee output.txt
```

On a system with two or more visible CUDA GPUs, running without `--single` selects GPU 0 for X and GPU 1 for O. To validate physical dual-GPU execution, confirm that the program reports `Mode: DUAL GPU` and that alternating turns list different GPU indices.

## Actual Execution Results

The following console excerpt is from the supplied `output.txt`, not a simulated example.

```text
CUDA devices detected: 1
GPU 0: Tesla T4
Mode: SINGLE GPU FALLBACK

Final result: Draw
Total move processing time: 1.197 ms
Game history saved to game_history.csv
```

### Full Notebook Output (`Multi_GPU_Tic_Tac_Toe_CUDA.ipynb`)

The outputs below are fetched directly from the executed cells in `Multi_GPU_Tic_Tac_Toe_CUDA.ipynb`.

#### 1. GPU and CUDA Compiler Verification (`!nvidia-smi` and `!nvcc --version`)

```text
Sat Nov 28 16:10:11 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
| N/A   45C    P8             10W /   70W |       0MiB /  15360MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Wed_Aug_20_01:58:59_PM_PDT_2025
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0
```

#### 2. Game Execution Output (`./tic_tac_toe`)

```text
CUDA devices detected: 1
GPU 0: Tesla T4
Mode: SINGLE GPU FALLBACK

Initial board:
 . | . | .
---+---+---
 . | . | .
---+---+---
 . | . | .

Turn 1 | Player X | GPU 0 | Position 5 | 0.203 ms
 . | . | .
---+---+---
 . | X | .
---+---+---
 . | . | .

Turn 2 | Player O | GPU 0 | Position 9 | 0.028 ms
 . | . | .
---+---+---
 . | X | .
---+---+---
 . | . | O

Turn 3 | Player X | GPU 0 | Position 1 | 0.042 ms
 X | . | .
---+---+---
 . | X | .
---+---+---
 . | . | O

Turn 4 | Player O | GPU 0 | Position 7 | 0.025 ms
 X | . | .
---+---+---
 . | X | .
---+---+---
 O | . | O

Turn 5 | Player X | GPU 0 | Position 8 | 0.024 ms
 X | . | .
---+---+---
 . | X | .
---+---+---
 O | X | O

Turn 6 | Player O | GPU 0 | Position 2 | 0.023 ms
 X | O | .
---+---+---
 . | X | .
---+---+---
 O | X | O

Turn 7 | Player X | GPU 0 | Position 3 | 0.023 ms
 X | O | X
---+---+---
 . | X | .
---+---+---
 O | X | O

Turn 8 | Player O | GPU 0 | Position 6 | 0.023 ms
 X | O | X
---+---+---
 . | X | O
---+---+---
 O | X | O

Turn 9 | Player X | GPU 0 | Position 4 | 0.022 ms
 X | O | X
---+---+---
 X | X | O
---+---+---
 O | X | O

Final result: Draw
Total move processing time: 0.413 ms
Game history saved to game_history.csv
```

#### 3. Game History Table Output (`history.to_string(index=False)`)

```text
 turn player  gpu  position  elapsed_ms     board
    0      -   -1         0    0.000000 .........
    1      X    0         5    0.203348 ....X....
    2      O    0         9    0.028466 ....X...O
    3      X    0         1    0.042200 X...X...O
    4      O    0         7    0.024618 X...X.O.O
    5      X    0         8    0.024025 X...X.OXO
    6      O    0         2    0.022667 XO..X.OXO
    7      X    0         3    0.022813 XOX.X.OXO
    8      O    0         6    0.022798 XOX.XOOXO
    9      X    0         4    0.022408 XOXXXOOXO
```

#### 4. Notebook Visualization Output (`game_visualization.png`)

![Notebook output visualization showing the initial board and nine moves](game_visualization.png)

### Recorded game summary

| Metric | Observed result |
| --- | --- |
| Physical CUDA devices detected | 1 |
| Device | Tesla T4 |
| Execution mode | Single-GPU fallback |
| Competitors | X and O |
| Total turns | 9 |
| X moves | 5 |
| O moves | 4 |
| Final outcome | Draw |
| Total move processing time | 1.197 ms (rounded console value) |

### Turn-by-turn execution

The timings below are from the supplied standalone `game_history.csv`. Position numbers are one-based.

| Turn | Player | GPU | Position | Processing time (ms) | Board state |
| ---: | :---: | ---: | ---: | ---: | --- |
| 1 | X | 0 | 5 | 0.994472 | `....X....` |
| 2 | O | 0 | 9 | 0.027385 | `....X...O` |
| 3 | X | 0 | 1 | 0.022723 | `X...X...O` |
| 4 | O | 0 | 7 | 0.028529 | `X...X.O.O` |
| 5 | X | 0 | 8 | 0.035268 | `X...X.OXO` |
| 6 | O | 0 | 2 | 0.023487 | `XO..X.OXO` |
| 7 | X | 0 | 3 | 0.021635 | `XOX.X.OXO` |
| 8 | O | 0 | 6 | 0.021685 | `XOX.XOOXO` |
| 9 | X | 0 | 4 | 0.021548 | `XOXXXOOXO` |

### Final board

```text
 X | O | X
---+---+---
 X | X | O
---+---+---
 O | X | O

Final result: Draw
```

The board is full, with no three matching symbols in any row, column or diagonal.

## Game Visualization

![Recorded CUDA Tic-Tac-Toe game history showing the initial board and nine moves](game_visualization.png)

*Figure 1. Actual recorded game progression: X is green, O is blue, and each turn identifies the selected CUDA device. Both competitors used GPU 0 in this recorded run.*

The visualization presents the empty board followed by the nine legal moves. The PNG shows game state and device assignment, not processing time. The supplied notebook and standalone CSV contain identical move sequences and different timing measurements, so the visualization is consistent with both records.

- [View the full-size game visualization](game_visualization.png)
- [View the executed Colab notebook](Multi_GPU_Tic_Tac_Toe_CUDA.ipynb)
- [View the raw console output](output.txt)
- [View the game history CSV](game_history.csv)
- [View the CUDA source code](tic_tac_toe.cu)

### CSV format

```csv
turn,player,gpu,position,elapsed_ms,board
0,-,-1,0,0,.........
1,X,0,5,0.994472,....X....
```

The initial record has turn `0`, player `-`, GPU `-1`, position `0` and elapsed time `0`; these values indicate that no move has yet been executed. All subsequent records contain the player, actual GPU index, one-based move position, host-measured duration and row-major board string.

## Performance Analysis

### Measurements from the standalone CSV

| Metric | Value |
| --- | ---: |
| Total processing time (sum of nine moves) | 1.196732 ms |
| Average processing time per move | 0.132970 ms |
| First move | 0.994472 ms |
| Average for moves 2–9 | 0.025283 ms |
| Fastest move | 0.021548 ms |
| Slowest move | 0.994472 ms |

The first move was slower than the later moves. First-use CUDA overhead is a possible explanation, but the timing data alone does not establish the cause.

The timer starts before device selection and ends after the selected move is copied back to the host. It includes device selection, host-to-device transfer, kernel launch, synchronization and device-to-host transfer. It excludes setup allocations, board printing, CSV writing and final cleanup. These values are **not kernel-only execution times**, and the sum is not the wall-clock runtime of the entire program.

### Separate notebook timing record

The saved notebook reports a total of **0.413 ms** and a first move of approximately **0.203 ms**, whereas the standalone `output.txt` reports **1.197 ms**. The move sequences and outcomes match. These are distinct recorded timing sets; the exact order of the recordings is not established. The detailed performance table above consistently uses the standalone CSV rather than mixing measurements.

This single-GPU evidence does not establish a dual-GPU speedup or a GPU-versus-CPU speedup. A controlled comparison would require repeated trials, warm-up runs, comparable timing boundaries and a CPU baseline.

### Computational complexity

For a general count of candidate positions, each legal candidate tests winning lines and copies the board. This implementation has a fixed nine-cell board and eight winning lines, so its work and storage are bounded constants. Candidate evaluation is distributed across nine threads, followed by a serial scan of nine scores. The board is too small to exploit GPU throughput effectively.

## Validation and Testing

The supplied source matches the embedded CUDA code in the notebook. The exported game history was checked for valid transitions, alternation of players, valid empty-cell selection and absence of a winning line. This is an inspection of recorded results, not an independent CUDA execution or a comprehensive automated test suite.

| Check | Status |
| --- | --- |
| GPU detected and named | Observed in log and notebook |
| CUDA compilation and execution | Successful execution recorded in notebook |
| Single-GPU fallback | Observed |
| Nine alternating legal moves | Verified against supplied CSV |
| Full board and no winning line | Verified against supplied CSV |
| Matching board sequence across notebook and standalone CSV | Verified |
| Console output and visualization | Supplied |
| Physical dual-GPU execution | Not verified |
| Forced `--single` execution | Not separately evidenced |
| No-GPU error handling, early wins and all tie cases | Implemented paths; dedicated tests not supplied |

### Suggested additional testing

- Test immediate winning moves and defensive blocking on predefined board states.
- Test both tie-breaking rules and invalid/occupied candidates.
- Test winner detection for all rows, columns and diagonals.
- Run on a machine with two physical CUDA GPUs and verify both device IDs in the console and CSV.
- Exercise the `--single` option on that machine for comparison.
- Repeat executions and compare timing distributions without mixing different runs.

## Limitations

- The recorded environment supplied only one physical GPU; the implemented dual-GPU mode remains unverified on actual dual-GPU hardware.
- The deterministic tactical heuristic does not search future game trees or guarantee unbeatable play.
- Both players execute sequentially under CPU coordination; this is not a concurrent multi-GPU workload.
- Nine candidate threads are insufficient for high GPU occupancy or meaningful throughput benchmarking.
- The kernel assumes exactly nine threads in one block.
- The program implements automatic GPU-versus-GPU play only; there is no human-input mode or interactive GUI.
- Timing varies between executions; no CPU baseline or statistically controlled benchmarking is provided.
- CUDA error exits may bypass explicit buffer cleanup; normal completion releases both competitors' allocations.

## Future Enhancements

Potential extensions (not implemented in the supplied source):

- Validate on a machine with two physical CUDA GPUs.
- Add minimax or alpha-beta search for stronger strategic play.
- Add configurable strategies and tournament-style match statistics.
- Process multiple independent game boards in parallel to increase GPU utilization.
- Use CUDA events and profiling tools to measure kernel-only execution time.
- Add automated unit tests for scoring, winner detection and state transitions.
- Build an interactive graphical interface or human-versus-GPU mode.
- Extend the design to Connect Four or other larger games.

## Conclusion

This project illustrates a complete turn-based CUDA game workflow: selecting CUDA devices, managing per-competitor device memory, transferring board state, evaluating candidate moves in parallel, synchronizing threads, selecting a move and recording the result. The supplied Google Colab execution successfully completed nine legal moves on a Tesla T4 and resulted in a draw. The design supports two physical devices in code while preserving a practical single-GPU fallback for environments with limited GPU access.

## References

- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- [Google Colab](https://colab.research.google.com/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

---

**Academic use:** Review the applicable course Honor Code before submitting any project materials. Explain and demonstrate your own work, acknowledge assistance where required, and report the single-GPU test accurately. No claim of physical dual-GPU testing is made in this documentation.
