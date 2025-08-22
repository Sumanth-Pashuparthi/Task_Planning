import z3
import numpy as np
from enum import Enum
import pygame
import os
from PIL import Image
from typing import List, Tuple, Set, Dict, Optional

def debug_print_state(model, robot_vars, box_vars, reached_goal_vars, t, prefix=""):
    """Print the state of all variables at a given timestep."""
    print(f"\n{prefix}State at time {t}:")
    print("Robot positions (True positions):")
    for (i, j, time) in robot_vars.keys():  # Fixed unpacking
        if time == t:  # Only look at current timestep
            if z3.is_true(model.evaluate(robot_vars[(i, j, t)])):
                print(f"  Robot at ({i}, {j})")
    
    print("\nBox positions (True positions):")
    for (i, j, time) in box_vars.keys():  # Fixed unpacking
        if time == t:  # Only look at current timestep
            if z3.is_true(model.evaluate(box_vars[(i, j, t)])):
                print(f"  Box at ({i}, {j})")
    
    if t < len(reached_goal_vars):
        print(f"\nReached goal: {z3.is_true(model.evaluate(reached_goal_vars[t]))}")

def debug_print_constraints(solver):
    """Print all constraints in the solver."""
    print("\nAll constraints:")
    for constraint in solver.assertions():
        print(f"  {constraint}")


class CellType(Enum):
    EMPTY = 0
    OBSTACLE = 1
    BOX = 2
    ROBOT = 3
    GOAL = 4

class SokobanIcePuzzle:
    def __init__(self, grid: List[List[int]]):
        self.grid = np.array(grid)
        self.height, self.width = self.grid.shape
        self.robot_pos = None
        self.goal_pos = None
        self.box_positions = set()
        self._parse_grid()

    def _parse_grid(self):
        for i in range(self.height):
            for j in range(self.width):
                if self.grid[i][j] == CellType.ROBOT.value:
                    self.robot_pos = (i, j)
                    self.grid[i][j] = CellType.EMPTY.value  # Clear robot position for movement
                elif self.grid[i][j] == CellType.GOAL.value:
                    self.goal_pos = (i, j)
                elif self.grid[i][j] == CellType.BOX.value:
                    self.box_positions.add((i, j))
                    self.grid[i][j] = CellType.EMPTY.value  # Clear box position for movement

    def _is_box_at(self, pos: Tuple[int, int], box_positions: Set[Tuple[int, int]]) -> bool:
        """Check if there's a box at the given position."""
        return pos in box_positions
    
    def calculate_move(self, start_pos: Tuple[int, int], direction: Tuple[int, int], 
                  box_positions: Set[Tuple[int, int]]) -> Tuple[Tuple[int, int], Optional[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        """
        Calculate final positions after a move in a direction.
        Returns:
            - Robot's final position
            - If box was pushed: (original box pos, final box pos), else None
        """
        di, dj = direction
        curr_pos = start_pos
        next_pos = (curr_pos[0] + di, curr_pos[1] + dj)
        
        # If can't move in this direction at all
        if not self._is_valid_position(next_pos):
            return start_pos, None
            
        # Check if next position has a box
        if next_pos in box_positions:
            # Calculate where box would move to
            box_curr = next_pos
            box_next = (box_curr[0] + di, box_curr[1] + dj)
            
            # If box can't move, robot stays put
            if not self._is_valid_position(box_next) or box_next in box_positions:
                return start_pos, None
                
            # Box moves until it hits something
            box_final = box_curr  # Initialize to current box position
            while self._is_valid_position(box_next) and box_next not in box_positions:
                box_final = box_next
                box_next = (box_final[0] + di, box_final[1] + dj)
            
            # Robot ends up one position before the box's final position
            robot_final = (box_final[0] - di, box_final[1] - dj)
            return robot_final, (next_pos, box_final)
        
        # No box - slide until hitting obstacle or box
        curr_pos = next_pos
        while (self._is_valid_position((curr_pos[0] + di, curr_pos[1] + dj)) and 
            not (curr_pos[0] + di, curr_pos[1] + dj) in box_positions):
            curr_pos = (curr_pos[0] + di, curr_pos[1] + dj)
            
        return curr_pos, None
    
    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """Check if position is within grid and not a static obstacle."""
        return (0 <= pos[0] < self.height and 
                0 <= pos[1] < self.width and 
                self.grid[pos[0], pos[1]] != CellType.OBSTACLE.value)

    def _get_sliding_path(self, start_pos: Tuple[int, int], direction: Tuple[int, int], 
                     box_positions: Set[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], Set[Tuple[int, int]], bool]]:
        """
        Get all possible stopping positions and box configurations when sliding in a direction.
        Returns list of (position, box_positions, is_goal) tuples.
        
        Cases:
        1. When robot hits a box:
        - Robot and box continue sliding together until box hits an obstacle
        - Both stop at their final positions
        - Box maintains its new position in subsequent steps
        2. When not hitting a box:
        - Robot slides until hitting obstacle
        - Box positions remain unchanged
        """
        path = []
        curr_pos = start_pos
        curr_boxes = box_positions.copy()
        next_pos = (curr_pos[0] + direction[0], curr_pos[1] + direction[1])
        
        # If can't make first move, return current position
        if not self._is_valid_position(next_pos):
            return [(curr_pos, curr_boxes, curr_pos == self.goal_pos)]
        
        # If next position has a box
        if next_pos in curr_boxes:
            # Start pushing sequence
            pushing_box_pos = next_pos
            while True:
                # Calculate next positions for both robot and box
                next_robot_pos = pushing_box_pos
                next_box_pos = (pushing_box_pos[0] + direction[0], pushing_box_pos[1] + direction[1])
                
                # If box can't continue moving, stop
                if not self._is_valid_position(next_box_pos) or next_box_pos in curr_boxes:
                    break
                    
                # Move robot to box's position and box to next position
                curr_pos = next_robot_pos
                curr_boxes.remove(pushing_box_pos)
                curr_boxes.add(next_box_pos)
                pushing_box_pos = next_box_pos
                
                # Check if we're at goal (but keep sliding)
                if curr_pos == self.goal_pos:
                    path.append((curr_pos, curr_boxes.copy(), True))
            
            # Add final position if not already recorded
            if not path or path[-1][0] != curr_pos:
                path.append((curr_pos, curr_boxes, curr_pos == self.goal_pos))
                
        else:
            # No box - robot slides until hitting obstacle or box
            while self._is_valid_position(next_pos) and next_pos not in curr_boxes:
                curr_pos = next_pos
                next_pos = (curr_pos[0] + direction[0], curr_pos[1] + direction[1])
                
                # Record if current position is goal (but keep sliding)
                if curr_pos == self.goal_pos:
                    path.append((curr_pos, curr_boxes, True))
            
            # Add final position if not already recorded
            if not path or path[-1][0] != curr_pos:
                path.append((curr_pos, curr_boxes, curr_pos == self.goal_pos))
        
        return path

    def get_valid_moves(self, pos: Tuple[int, int], box_positions: Set[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], Set[Tuple[int, int]], bool]]:
        """Get all valid moves from current position."""
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # right, down, left, up
        valid_moves = []
        
        for direction in directions:
            # Get sliding path for this direction
            moves = self._get_sliding_path(pos, direction, box_positions)
            valid_moves.extend(moves)
                
        return valid_moves

class SATPlanner:
    def __init__(self, puzzle: SokobanIcePuzzle, max_steps: int):
        self.puzzle = puzzle
        self.solver = z3.Solver()
        self.max_steps = max_steps

    def _create_state_variables(self):
        """Create Boolean variables for robot and box positions at each timestep."""
        robot_vars = {}
        box_vars = {}
        reached_goal_vars = []  # Track if goal is reached at each timestep
        
        for t in range(self.max_steps + 1):
            reached_goal_vars.append(z3.Bool(f"reached_goal_{t}"))
            for i in range(self.puzzle.height):
                for j in range(self.puzzle.width):
                    robot_vars[(i, j, t)] = z3.Bool(f"robot_{i}_{j}_{t}")
                    box_vars[(i, j, t)] = z3.Bool(f"box_{i}_{j}_{t}")
                    
        return robot_vars, box_vars, reached_goal_vars

    def _add_initial_state_constraints(self, robot_vars, box_vars, reached_goal_vars):
        """Add constraints for initial state."""
        # Robot initial position
        self.solver.add(robot_vars[(*self.puzzle.robot_pos, 0)])
        
        # One robot position at time 0
        for i in range(self.puzzle.height):
            for j in range(self.puzzle.width):
                if (i, j) != self.puzzle.robot_pos:
                    self.solver.add(z3.Not(robot_vars[(i, j, 0)]))

        # Box initial positions
        for i in range(self.puzzle.height):
            for j in range(self.puzzle.width):
                if (i, j) in self.puzzle.box_positions:
                    self.solver.add(box_vars[(i, j, 0)])
                else:
                    self.solver.add(z3.Not(box_vars[(i, j, 0)]))

        # Initially not at goal
        if self.puzzle.robot_pos != self.puzzle.goal_pos:
            self.solver.add(z3.Not(reached_goal_vars[0]))
        else:
            self.solver.add(reached_goal_vars[0])

    def _add_goal_state_constraints(self, robot_vars, reached_goal_vars):
        """Add constraints to ensure goal is reached at some point during the solution."""
        print("\nAdding goal state constraints...")
        print(f"Goal position: {self.puzzle.goal_pos}")
        
        # Goal is reached if robot was at goal position at any timestep
        goal_positions = [robot_vars[(*self.puzzle.goal_pos, t)] for t in range(self.max_steps + 1)]
        goal_disjunction = z3.Or(goal_positions)
        self.solver.add(goal_disjunction)
        print(f"Added constraint: Robot must reach goal at some timestep")
    
        # Connect reached_goal variables to actual robot position
        for t in range(self.max_steps + 1):
            self.solver.add(reached_goal_vars[t] == robot_vars[(*self.puzzle.goal_pos, t)])
            print(f"Connected reached_goal_{t} to robot position at goal")
        
        # At least one timestep must reach goal
        self.solver.add(z3.Or([reached_goal_vars[t] for t in range(self.max_steps + 1)]))
        print("Added constraint: Must reach goal at least once")

    
    def calculate_sliding_path(self, start_pos, direction, box_positions):
        """Calculate the sliding path and final positions for robot and box."""
        di, dj = direction
        curr_pos = start_pos
        path = [curr_pos]
        
        while True:
            next_pos = (curr_pos[0] + di, curr_pos[1] + dj)
            
            # Check if we hit boundary or obstacle
            if not self.puzzle._is_valid_position(next_pos):
                return path[-1], None  # Return final robot pos and no box movement
                
            # Check if we hit a box
            if next_pos in box_positions:
                # Calculate box's final position
                box_pos = next_pos
                box_next = (box_pos[0] + di, box_pos[1] + dj)
                
                # If box can't move, robot stops before it
                if not self.puzzle._is_valid_position(box_next):
                    return path[-1], None
                    
                # Find box's final position
                while self.puzzle._is_valid_position(box_next) and box_next not in box_positions:
                    box_pos = box_next
                    box_next = (box_pos[0] + di, box_pos[1] + dj)
                
                # Robot stops at position before box's original position
                return next_pos, box_pos
                
            # Continue sliding
            path.append(next_pos)
            curr_pos = next_pos


    def _add_movement_constraints(self, robot_vars, box_vars):
        
        print("\nAdding movement constraints...")
        
        for t in range(self.max_steps):
            print(f"\n=== Timestep {t} ===")
            
            # Only one robot position per timestep
            self.solver.add(z3.PbEq([
                (robot_vars[(i, j, t + 1)], 1)
                for i in range(self.puzzle.height)
                for j in range(self.puzzle.width)
                if self.puzzle._is_valid_position((i, j))
            ], 1))
            
            # Only one box position per timestep
            self.solver.add(z3.PbEq([
                (box_vars[(i, j, t + 1)], 1)
                for i in range(self.puzzle.height)
                for j in range(self.puzzle.width)
                if self.puzzle._is_valid_position((i, j))
            ], 1))
            
            # For each valid position
            for i in range(self.puzzle.height):
                for j in range(self.puzzle.width):
                    if not self.puzzle._is_valid_position((i, j)):
                        continue
                        
                    robot_here = robot_vars[(i, j, t)]
                    
                    # Robot can't share cell with box
                    self.solver.add(z3.Not(z3.And(robot_vars[(i, j, t)], box_vars[(i, j, t)])))
                    self.solver.add(z3.Not(z3.And(robot_vars[(i, j, t + 1)], box_vars[(i, j, t + 1)])))
                    
                    # Try each direction
                    moves = []  # Collect all possible moves
                    for di, dj in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                        next_pos = (i + di, j + dj)
                        
                        # Skip if next position is invalid
                        if not self.puzzle._is_valid_position(next_pos):
                            continue
                        
                        # Box pushing case
                        box_at_next = box_vars[(next_pos[0], next_pos[1], t)]
                        if self.puzzle._is_valid_position(next_pos):
                            box_next = (next_pos[0] + di, next_pos[1] + dj)
                            
                            # Only consider push if box can move
                            if self.puzzle._is_valid_position(box_next):
                                # Find box's final position
                                box_final = box_next
                                while (self.puzzle._is_valid_position((box_final[0] + di, box_final[1] + dj))):
                                    box_final = (box_final[0] + di, box_final[1] + dj)
                                
                                # Robot stops one position before box
                                robot_final = (box_final[0] - di, box_final[1] - dj)
                                
                                # print(f"Adding push: Robot ({i},{j})->{robot_final}, Box {next_pos}->{box_final}")
                                moves.append((
                                    robot_vars[(*robot_final, t + 1)],  # Robot final position
                                    box_vars[(*box_final, t + 1)],      # Box final position
                                    box_at_next,                        # Box must be at next_pos for push
                                    z3.Not(box_vars[(*next_pos, t + 1)]),  # Box leaves current position
                                    True  # This is a push move
                                ))
                        
                        # Sliding case
                        curr_pos = next_pos
                        next_pos = (curr_pos[0] + di, curr_pos[1] + dj)
                        while self.puzzle._is_valid_position(next_pos):
                            # Stop if hitting a box
                            if (next_pos[0], next_pos[1]) in self.puzzle.box_positions:
                                break
                            curr_pos = next_pos
                            next_pos = (curr_pos[0] + di, curr_pos[1] + dj)
                        
                        # print(f"Adding slide: Robot ({i},{j})->{curr_pos}")
                        moves.append((
                            robot_vars[(*curr_pos, t + 1)],  # Robot final position
                            None,  # No box movement
                            None,
                            None,
                            False  # This is a slide move
                        ))
                    
                    # If robot is here, must make a valid move
                    if moves:
                        self.solver.add(z3.Implies(robot_here, 
                            z3.Or(*[move[0] for move in moves])))
                        
                        # Add box constraints for chosen move
                        for move in moves:
                            if move[4]:  # If this is a push move
                                # If this move is chosen and there's a box to push
                                self.solver.add(z3.Implies(
                                    z3.And(robot_here, move[0], move[2]),  # Robot here, move chosen, box present
                                    move[1]  # Box moves to final position
                                ))
                    
                    # Box persistence - a box stays in its position unless pushed
                    for box_i in range(self.puzzle.height):
                        for box_j in range(self.puzzle.width):
                            if not self.puzzle._is_valid_position((box_i, box_j)):
                                continue
                            
                            # Box stays unless being pushed
                            being_pushed = z3.Or(*[
                                z3.And(
                                    robot_vars[(box_i - di, box_j - dj, t)],  # Robot in pushing position
                                    box_vars[(box_i, box_j, t)],              # Box is here
                                    robot_vars[(pos[0], pos[1], t + 1)]       # Robot moved in push direction
                                )
                                for di, dj in [(0, 1), (1, 0), (0, -1), (-1, 0)]
                                for pos in [(box_i + di, box_j + dj)]  # Position after push
                                if self.puzzle._is_valid_position((box_i - di, box_j - dj))
                                and self.puzzle._is_valid_position(pos)
                            ])
                            
                            # If box is here and not being pushed, it stays
                            self.solver.add(z3.Implies(
                                z3.And(box_vars[(box_i, box_j, t)], z3.Not(being_pushed)),
                                box_vars[(box_i, box_j, t + 1)]
                            ))

    
    def solve(self):
        """Solve the puzzle and return sequence of moves and box positions."""
        robot_vars, box_vars, reached_goal_vars = self._create_state_variables()
        
        self._add_initial_state_constraints(robot_vars, box_vars, reached_goal_vars)
        self._add_goal_state_constraints(robot_vars, reached_goal_vars)
        self._add_movement_constraints(robot_vars, box_vars)
        
        if self.solver.check() == z3.sat:
            model = self.solver.model()
            robot_path = []
            box_positions_path = []
            
            for t in range(self.max_steps + 1):
                # Find robot position
                for i in range(self.puzzle.height):
                    for j in range(self.puzzle.width):
                        if z3.is_true(model.evaluate(robot_vars[(i, j, t)])):
                            robot_path.append((i, j))
                            break

                # Find box positions
                current_box_positions = set()
                for i in range(self.puzzle.height):
                    for j in range(self.puzzle.width):
                        if z3.is_true(model.evaluate(box_vars[(i, j, t)])):
                            current_box_positions.add((i, j))
                box_positions_path.append(current_box_positions)
                
                # Verify goal reached at final step
                if t == self.max_steps and not z3.is_true(model.evaluate(reached_goal_vars[t])):
                    return None, None

            return robot_path, box_positions_path
        return None, None
    
    def debug_solve(self):
        """Solve and print  debugging information."""
        print("\nInitializing solver variables...")
        robot_vars, box_vars, reached_goal_vars = self._create_state_variables()
        
        print("\nAdding initial state constraints...")
        self._add_initial_state_constraints(robot_vars, box_vars, reached_goal_vars)
        print(f"Initial robot position: {self.puzzle.robot_pos}")
        print(f"Goal position: {self.puzzle.goal_pos}")
        
        print("\nAdding goal state constraints...")
        self._add_goal_state_constraints(robot_vars, reached_goal_vars)
        
        print("\nAdding movement constraints...")
        self._add_movement_constraints(robot_vars, box_vars)
        
        print("\nChecking solver...")
        result = self.solver.check()
        print(f"Solver result: {result}")
        
        if result == z3.sat:
            model = self.solver.model()
            robot_path = []
            box_positions_path = []
            
            print("\nExtracting solution path...")
            for t in range(self.max_steps + 1):
                # Find robot and box positions at current timestep
                robot_pos = None
                current_box_positions = set()
                
                for i in range(self.puzzle.height):
                    for j in range(self.puzzle.width):
                        if z3.is_true(model.evaluate(robot_vars[(i, j, t)])):
                            robot_pos = (i, j)
                        if z3.is_true(model.evaluate(box_vars[(i, j, t)])):
                            current_box_positions.add((i, j))
                
                if not robot_pos:
                    print(f"ERROR: No robot position found at step {t}")
                    return None, None
                
                robot_path.append(robot_pos)
                box_positions_path.append(current_box_positions)
                
                debug_print_state(model, robot_vars, box_vars, reached_goal_vars, t, 
                                prefix=f"Step {t}: ")
                
                # Verify valid moves using box positions from previous timestep
                if t > 0:
                    prev_pos = robot_path[t-1]
                    prev_boxes = box_positions_path[t-1]  # Use previous box positions for validation
                    valid_moves = self.puzzle.get_valid_moves(prev_pos, prev_boxes)
                    valid_positions = []
                    valid_box_configs = []
                    
                    for pos, boxes, _ in valid_moves:
                        valid_positions.append(pos)
                        valid_box_configs.append(boxes)
                    
                    if robot_pos not in valid_positions:
                        matching_config = None
                        for i, (pos, boxes) in enumerate(zip(valid_positions, valid_box_configs)):
                            if pos == robot_pos and boxes == current_box_positions:
                                matching_config = boxes
                                break
                                
                        if not matching_config:
                            print(f"ERROR: Invalid move from {prev_pos} to {robot_pos}")
                            print(f"Previous boxes: {prev_boxes}")
                            print(f"Current boxes: {current_box_positions}")
                            print(f"Valid moves were: {valid_positions}")
                            print(f"With box configurations: {valid_box_configs}")
                            return None, None
                
                # Verify goal conditions at final step
                if t == self.max_steps:
                    if robot_pos != self.puzzle.goal_pos:
                        print("ERROR: Robot not at goal position at final step!")
                        return None, None
                    if not z3.is_true(model.evaluate(reached_goal_vars[t])):
                        print("ERROR: Goal not reached at final step!")
                        return None, None
            
            return robot_path, box_positions_path
        return None, None

def visualize_solution(puzzle: SokobanIcePuzzle, robot_path: List[Tuple[int, int]], 
                      box_positions_path: List[Set[Tuple[int, int]]]):
    """Visualize the solution path including box movements."""
    symbols = {
        CellType.EMPTY.value: '.',
        CellType.OBSTACLE.value: '#',
        CellType.BOX.value: 'B',
        CellType.ROBOT.value: 'R',
        CellType.GOAL.value: 'G'
    }
    
    print("\nSolution path:")
    for step, (robot_pos, box_positions) in enumerate(zip(robot_path, box_positions_path)):
        grid_copy = puzzle.grid.copy()
        # Place goal
        grid_copy[puzzle.goal_pos] = CellType.GOAL.value
        # Place boxes
        for box_pos in box_positions:
            grid_copy[box_pos] = CellType.BOX.value
        # Place robot (overlays goal if reached)
        grid_copy[robot_pos] = CellType.ROBOT.value
        
        print(f"\nStep {step}:")
        for row in grid_copy:
            print(" ".join(symbols[cell] for cell in row))
        print()



def find_minimum_steps_solution(puzzle: SokobanIcePuzzle, initial_steps: int = 1, max_attempt: int = 20):
    """Find solution with minimum number of steps."""
    print("\nInitial state:")
    visualize_state(puzzle, puzzle.robot_pos, puzzle.box_positions)
    
    for steps in range(initial_steps, max_attempt + 1):
        print(f"\nTrying to solve with {steps} steps...")
        planner = SATPlanner(puzzle, steps)
        solution = planner.debug_solve()  # Using debug_solve instead of solve temporarily
        
        if solution[0]:  # Check robot_path exists
            print(f"\nFound solution with minimum {steps} steps!")
            visualize_solution(puzzle, *solution)
            return solution, steps
        else:
            print("\nCurrent state (no solution found):")
            visualize_state(puzzle, puzzle.robot_pos, puzzle.box_positions)
            
    print(f"\nNo solution found with up to {max_attempt} steps!")
    return (None, None), None

def visualize_state(puzzle: SokobanIcePuzzle, robot_pos: Tuple[int, int], box_positions: Set[Tuple[int, int]]):
    """Visualize current state of the puzzle."""
    symbols = {
        CellType.EMPTY.value: '.',
        CellType.OBSTACLE.value: '#',
        CellType.BOX.value: 'B',
        CellType.ROBOT.value: 'R',
        CellType.GOAL.value: 'G'
    }
    
    grid_copy = puzzle.grid.copy()
    # Place goal
    grid_copy[puzzle.goal_pos] = CellType.GOAL.value
    # Place boxes
    for box_pos in box_positions:
        grid_copy[box_pos] = CellType.BOX.value
    # Place robot (overlays goal if reached)
    grid_copy[robot_pos] = CellType.ROBOT.value
    
    for row in grid_copy:
        print(" ".join(symbols[cell] for cell in row))
    print()

def visualize_solution_with_pygame(puzzle, robot_path, box_positions_path, output_gif="solution.gif"):
    
    cell_size = 50  # Size of each cell in pixels
    width, height = puzzle.width * cell_size, puzzle.height * cell_size
    colors = {
        "empty": (255, 255, 255),  # White
        "obstacle": (50, 50, 50),  # Dark Gray
        "box": (255, 165, 0),  # Orange
        "robot": (0, 0, 255),  # Blue
        "goal": (255, 0, 0),  # Red
    }

    # Initialize PyGame
    pygame.init()
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Sokoban Ice Puzzle Solution")
    clock = pygame.time.Clock()

    # Function to draw the grid
    def draw_grid(robot_pos, box_positions):
        screen.fill(colors["empty"])
        for i in range(puzzle.height):
            for j in range(puzzle.width):
                cell_type = puzzle.grid[i, j]
                color = (
                    colors["obstacle"] if cell_type == CellType.OBSTACLE.value else colors["empty"]
                )
                pygame.draw.rect(
                    screen,
                    color,
                    pygame.Rect(j * cell_size, i * cell_size, cell_size, cell_size),
                )

        # Draw goal
        gx, gy = puzzle.goal_pos
        pygame.draw.rect(
            screen,
            colors["goal"],
            pygame.Rect(gy * cell_size, gx * cell_size, cell_size, cell_size),
        )

        # Draw boxes
        for bx, by in box_positions:
            pygame.draw.rect(
                screen,
                colors["box"],
                pygame.Rect(by * cell_size, bx * cell_size, cell_size, cell_size),
            )

        # Draw robot
        rx, ry = robot_pos
        pygame.draw.circle(
            screen,
            colors["robot"],
            (ry * cell_size + cell_size // 2, rx * cell_size + cell_size // 2),
            cell_size // 3,
        )

    # Capture frames for GIF
    frames = []
    for step, (robot_pos, box_positions) in enumerate(zip(robot_path, box_positions_path)):
        draw_grid(robot_pos, box_positions)
        pygame.display.flip()

        # Save current frame as image
        frame_path = f"frame_{step}.png"
        pygame.image.save(screen, frame_path)
        frames.append(frame_path)

        # Control visualization speed
        clock.tick(2)  # 2 steps per second

    # Save frames as GIF
    images = [Image.open(frame) for frame in frames]
    images[0].save(
        output_gif,
        save_all=True,
        append_images=images[1:],
        optimize=False,
        duration=500,  # 500ms per frame
        loop=0,
    )

    
    for frame in frames:
        os.remove(frame)

    print(f"Solution saved as {output_gif}.")
    pygame.quit()


if __name__ == "__main__":
    #scene7
    grid = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 3, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 0, 4, 0, 1, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 2, 0, 0, 0, 1],
        [1, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]

    # grid = [
    #     [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    #     [1, 0, 0, 1, 0, 0, 0, 0, 0, 1],
    #     [1, 0, 0, 0, 0, 0, 0, 0, 4, 1],
    #     [1, 0, 0, 0, 0, 0, 0, 1, 0, 1],
    #     [1, 3, 1, 0, 0, 1, 0, 0, 0, 1],
    #     [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    # ]

    # grid = [
    #     [1, 1, 1, 1, 1, 1, 1, 1],
    #     [1, 1, 3, 0, 1, 0, 0, 1],
    #     [1, 0, 2, 0, 0, 2, 0, 1],
    #     [1, 0, 0, 1, 0, 0, 1, 1],
    #     [1, 0, 0, 0, 0, 2, 0, 1],
    #     [1, 0, 1, 0, 4, 0, 0, 1],
    #     [1, 0, 0, 1, 0, 2, 0, 1],
    #     [1, 1, 1, 1, 1, 1, 1, 1]
    # ]

    puzzle = SokobanIcePuzzle(grid)
    (robot_path, box_positions_path), steps = find_minimum_steps_solution(puzzle)

    if robot_path:
        visualize_solution_with_pygame(puzzle, robot_path, box_positions_path)
