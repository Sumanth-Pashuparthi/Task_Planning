# Sokoban on Ice
A unique twist on the classic Sokoban puzzle game where both the robot and boxes slide on ice until they hit an obstacle. This implementation uses a SAT Solver and Breadth-First Search (BFS) algorithm to find optimal solutions to the puzzles.

# SAT Solver Approach

## Requirements
- Z3 Solver
- numpy

Run this command to install these requirements:
```bash
pip install z3-solver numpy
```

# Instructions to Run the Files

- Scene 7
```bash
python3 Scene7_working_final.py
```

- Scene 8
```bash
python3 Scene8_Scene9_final.py
```

- Scene 9

Uncomment the grid corresponding to Scene 9 in the main function and run the command.
The grids are in lines 344 - 362 in the file Scene8_Scene9_final.py

```bash
python3 Scene8_Scene9_final.py
```

# BFS Approach



## Requirements

- Python 3.7+
- Pygame
- Standard Python libraries: collections, dataclasses, typing, time, datetime, csv, os

## Installation

1. Clone this repository/download this zip file:
```bash
cd Group7/BFS_approach(Bonus)
```

2. Install the required dependencies:
```bash
pip install pygame
```

## How to Run the File

```bash
python bfs.py
```

### Controls
- **SPACE** - Activate the automated solver
- **R** - Reset the current level

### Game Elements
- Red square: Robot
- Blue squares: Boxes
- Black squares: Walls
- Green square: Goal
- Light blue background: Ice (sliding surface)

## Levels

1. **Basic Level** - Simple puzzle with one box
2. **Ice Sliding Challenge** - Focus on sliding mechanics
3. **Multi-box Puzzle** - Complex puzzle with multiple boxes

## Technical Details

### Game Mechanics
- Both the robot and boxes slide until they hit an obstacle (wall, box, or grid boundary)
- The robot can push boxes, which will also slide until they hit an obstacle
- A level is solved when the robot reaches the goal position

### Solver Implementation
- Uses Breadth-First Search (BFS) algorithm
- Guarantees optimal solutions (minimum number of moves)
- Tracks performance metrics:
  - Number of nodes explored
  - Solution length
  - Runtime

### Performance Tracking
The game automatically saves performance metrics to `sokoban_metrics.csv`, including:
- Level number
- Solution length
- Number of nodes explored
- Runtime
- Timestamp

## Project Structure

- `GameState` class: Represents the game state including robot position and box positions
- `SokobanIce` class: Main game logic and visualization
- Helper functions for metrics saving and game initialization

## Authors

- Kaushik
- Keerthana
- Sumanth
- Tarun

