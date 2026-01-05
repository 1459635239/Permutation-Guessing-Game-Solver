# Permutation Guessing Game Solver

Welcome to the **Permutation Guessing Game Solver** project! This tool is designed to solve a challenging logical puzzle where the goal is to guess a secret permutation of numbers $[1, M]$ using the fewest possible attempts.

## 🧩 The Game


**Objective**: Find the secret permutation (a specific order of numbers from 1 to $M$).

**Rules**:
1.  You make a guess (a permutation).
2.  The system tells you **how many numbers are in the correct position** (Matches).
3.  You repeat until you find the exact sequence.

This is similar to **Wordle** or **Mastermind**, but for mathematical permutations. It is also widely known as **"Match The Bottle Colour Challenge"** or **"颜色配对挑战"**.
For example, at $M=20$, there are over $2.4 \times 10^{18}$ possibilities!

## 🚀 Key Features

*   **Multiple Strategies**:
    *   **Logic Solver (`--logic`)**: A deterministic, step-by-step engine that uses the "Baseline Match" rule to rigorously prune the search space.
    *   **Prob Solver (`--prob`)**: A hybrid strategy combining the Logic engine with **Sinkhorn Normalization** and **Active Learning** (Gradient Descent) to handle complex constraints probabilistically.
    *   **Entropy Solver (`--entropy`)**: A theoretically optimal solver (for small $M$) that maximizes information gain (Shannon Entropy) at every step.

## 🛠️ Installation & Usage

### Prerequisites
*   Python 3.x
*   `numpy` (for ProbSolver acceleration)

### Quick Start

Run the automatic player with your desired range ($M$) and strategy:

```bash
# Using Entropy Search (Best for M <= 7 due to complexity)
python auto_player.py 6 --entropy

# Cleanest & Fastest Strategy (Recommended for M=20)
python auto_player.py 20 --prob

# Validating the Pure Logic Engine
python auto_player.py 200 --logic
```

### Command Line Arguments
*   `M`: The size of the permutation (default: 5).
*   `--prob`: Use the **Hybrid Probabilistic Solver** (Recommended for large M).
*   `--logic`: Use the **Pure Logical Solver** (Incremental Deterministic).
*   `--entropy`: Use the **Entropy Solver** (Exhaustive search, slow for large M).

## 🧠 Algorithms Under the Hood

### 1. Incremental Deterministic Strategy (Logic Solver)
This strategy solves the permutation **one position at a time** (from left to right).
*   It constructs a guess: `[Fixed Prefix] + [Test Value] + [Random Suffix]`.
*   **The "Baseline" Rule**: If the number of matches equals the length of the fixed prefix, we know mathematically that:
    1.  The `Test Value` is **wrong**.
    2.  The **ENTIRE** Random Suffix is **wrong** for their respective positions.
*   This allows the solver to eliminate massive portions of the search space in a single step.

### 2. Hybrid Sinkhorn Strategy (Prob Solver)
Combines the strict constraints of the Logic Solver with probabilistic modeling:
*   Maintains a **Logits Matrix** representing the probability of number $j$ being at position $i$.
*   Uses **Sinkhorn Normalization** to ensure the matrix is doubly-stochastic (rows and columns sum to 1).
*   Uses **Gradient Descent** to learn from "inconsistent" guesses, pushing the model towards the secret solution even when logic constraints are loose.

### 3. Information-Theoretic Strategy (Entropy Solver)
This method calculates the **Shannon Entropy** for every possible candidate to find the guess that maximizes information gain.
*   **Optimal Strategy**: Mathematically guarantees the most efficient path to the solution by halving the search space (on average) as effectively as possible.
*   **Small M Only**: Because it requires enumerating all $M!$ permutations to ensure uniqueness and accuracy, it is only viable for small $M$ (e.g., $M \le 7$). For larger $M$, the computational cost becomes prohibitive, which is why the **Logic** and **Prob** solvers are preferred for $M=20$.

## 📂 Project Structure

*   `auto_player.py`: Main entry point and game controller.
*   `prob_solver.py`: The Hybrid Solver implementation.
*   `logical_solver.py`: The Step-by-Step Logic engine.
*   `entropy_solver.py`: The Information-Theoretic solver.
*   `permutation_game.py`: Standalone game environment logic.
