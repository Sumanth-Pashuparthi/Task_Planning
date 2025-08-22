# SAT-based Blocks World Planner

A SAT-based planner for solving the Blocks World problem, including handling of Sussman anomalies. This implementation uses the Z3 SMT solver to find optimal solutions for block rearrangement problems.

## Features

### Complete State Space Coverage
- Handles all 13 valid 3-block configurations:
  - All blocks on table (1 state)
  - One block on another, one on table (6 states)
  - One block on another which is on a third block (6 states)
- Tests all 169 possible state-to-state problems
- Achieves 100% success rate

### Sussman Anomaly Detection
- Automatically detects and handles Sussman anomaly cases
- Provides visual step-by-step solutions
- Shows detailed analysis of blocking relationships

### Performance Analysis
- Tracks solution success rates
- Analyzes state complexity
- Monitors solution steps
- Identifies common patterns

## Requirements

- Python 3.7+
- Z3 Solver
- Tkinter (for GUI)
- Matplotlib
- tqdm (optional, for progress bars)

## Installation

1. Install the required dependencies:
```bash
pip install z3-solver matplotlib tqdm
```

## Usage

The planner can be run in two modes:

### 1. GUI Mode (Default)
```bash
python SA_SAT.py
```
- Interactive interface for setting initial and goal states
- Visual solution display
- Step-by-step animation
- Sussman anomaly analysis

### 2. Testing Mode
```bash
python SA_SAT.py --mode test --verbose
```
- Runs comprehensive testing of all possible state combinations
- Provides detailed performance metrics
- Shows success rates and pattern analysis

### Additional Arguments
- `--verbose`: Enable detailed output for test mode

## Technical Details

### SAT Encoding
- Uses boolean variables for block positions and clear states
- Enforces physical constraints
- Handles frame axioms
- Optimizes for minimal solution steps

### Key Components
- `BlocksWorldSATPlanner`: Core planning logic
- `SolutionWindow`: GUI visualization
- `test_all_combinations`: Comprehensive testing
- State generation and analysis utilities

## Performance Metrics

The planner tracks:
- Solution success rate (100%)
- Average solution steps
- State complexity metrics
- Pattern analysis in solutions

## Authors

- Tarun
- Kaushik
- Keerthana
- Sumanth


## Acknowledgments

Based on the classic Blocks World domain and Sussman anomaly research.