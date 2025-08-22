import z3
import numpy as np
from enum import Enum
import pygame
import os
from PIL import Image
from typing import List, Tuple, Set, Dict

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
        """
        path = []
        curr_pos = start_pos
        curr_boxes = box_positions.copy()
        next_pos = (curr_pos[0] + direction[0], curr_pos[1] + direction[1])
        pushing_box = None

        while self._is_valid_position(next_pos):
            # Check if we hit a box
            if next_pos in curr_boxes and not pushing_box:
                pushing_box = next_pos
                curr_boxes.remove(pushing_box)
                box_next = (next_pos[0] + direction[0], next_pos[1] + direction[1])
                
                # If box can't move, stop here
                if not self._is_valid_position(box_next) or box_next in curr_boxes:
                    path.append((curr_pos, curr_boxes, curr_pos == self.goal_pos))
                    break
                
                # Box starts sliding
                pushing_box = box_next
                curr_boxes.add(box_next)
            
            # Update positions
            curr_pos = next_pos
            next_pos = (curr_pos[0] + direction[0], curr_pos[1] + direction[1])
            
            # If pushing box, update its position too
            if pushing_box:
                box_next = (pushing_box[0] + direction[0], pushing_box[1] + direction[1])
                if self._is_valid_position(box_next) and box_next not in curr_boxes:
                    curr_boxes.remove(pushing_box)
                    curr_boxes.add(box_next)
                    pushing_box = box_next
                else:
                    # Box hits obstacle, stop here
                    path.append((curr_pos, curr_boxes, curr_pos == self.goal_pos))
                    break
            else:
                # Add current position as potential stopping point if it's the goal
                if curr_pos == self.goal_pos:
                    path.append((curr_pos, curr_boxes.copy(), True))

        # Add final position if not already added
        if not path or path[-1][0] != curr_pos:
            path.append((curr_pos, curr_boxes, curr_pos == self.goal_pos))
            
        return path

    def get_valid_moves(self, pos: Tuple[int, int], box_positions: Set[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], Set[Tuple[int, int]], bool]]:
        """Get all valid moves from current position."""
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # right, down, left, up
        valid_moves = []
        
        for direction in directions:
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
        
        for t in range(self.max_steps + 1):
            for i in range(self.puzzle.height):
                for j in range(self.puzzle.width):
                    robot_vars[(i, j, t)] = z3.Bool(f"robot_{i}_{j}_{t}")
                    box_vars[(i, j, t)] = z3.Bool(f"box_{i}_{j}_{t}")
                    
        return robot_vars, box_vars

    def _add_initial_state_constraints(self, robot_vars, box_vars):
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

    def _add_goal_state_constraints(self, robot_vars):
        """Robot must reach goal at exactly max_steps."""
        self.solver.add(robot_vars[(*self.puzzle.goal_pos, self.max_steps)])
        for t in range(self.max_steps):
            self.solver.add(z3.Not(robot_vars[(*self.puzzle.goal_pos, t)]))

    def _add_movement_constraints(self, robot_vars, box_vars):
        """Add constraints for valid movements including box pushing."""
        for t in range(self.max_steps + 1):
            # Exactly one robot position per timestep
            robot_pos_constraints = []
            for i in range(self.puzzle.height):
                for j in range(self.puzzle.width):
                    robot_pos_constraints.append(robot_vars[(i, j, t)])
            self.solver.add(z3.PbEq([(pos, 1) for pos in robot_pos_constraints], 1))

            # Exactly right number of boxes per timestep
            box_count = len(self.puzzle.box_positions)
            box_pos_constraints = []
            for i in range(self.puzzle.height):
                for j in range(self.puzzle.width):
                    box_pos_constraints.append(box_vars[(i, j, t)])
            self.solver.add(z3.PbEq([(pos, 1) for pos in box_pos_constraints], box_count))

            if t < self.max_steps:
                # Movement constraints for each position
                for i in range(self.puzzle.height):
                    for j in range(self.puzzle.width):
                        # Get current box positions
                        curr_box_positions = set()
                        for bi in range(self.puzzle.height):
                            for bj in range(self.puzzle.width):
                                if (bi, bj) in self.puzzle.box_positions:
                                    curr_box_positions.add((bi, bj))

                        # Get valid moves from current position
                        valid_moves = self.puzzle.get_valid_moves((i, j), curr_box_positions)
                        
                        if valid_moves:
                            move_conditions = []
                            for next_pos, next_boxes, is_goal in valid_moves:
                                # Create condition for this move
                                move_cond = robot_vars[(*next_pos, t + 1)]
                                
                                # Add box position updates
                                for box_pos in next_boxes:
                                    move_cond = z3.And(move_cond, box_vars[(*box_pos, t + 1)])
                                    
                                move_conditions.append(move_cond)

                            self.solver.add(
                                z3.Implies(
                                    robot_vars[(i, j, t)],
                                    z3.Or(move_conditions)
                                )
                            )

    def solve(self) -> Tuple[List[Tuple[int, int]], List[Set[Tuple[int, int]]]]:
        """Solve the puzzle and return sequence of moves and box positions."""
        robot_vars, box_vars = self._create_state_variables()
        
        self._add_initial_state_constraints(robot_vars, box_vars)
        self._add_goal_state_constraints(robot_vars)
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

            return robot_path, box_positions_path
        return None, None



def find_minimum_steps_solution(puzzle: SokobanIcePuzzle, initial_steps: int = 1, max_attempt: int = 20):
    """Find solution with minimum number of steps."""
    for steps in range(initial_steps, max_attempt + 1):
        print(f"Trying to solve with {steps} steps...")
        planner = SATPlanner(puzzle, steps)
        solution = planner.solve()
        
        if solution[0]:  # Check robot_path exists
            print(f"\nFound solution with minimum {steps} steps!")
            return solution, steps
            
    print(f"No solution found with up to {max_attempt} steps!")
    return (None, None), None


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

    # Scene_8
    grid = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 4, 1],
        [1, 0, 0, 0, 0, 0, 0, 1, 0, 1],
        [1, 3, 1, 0, 0, 1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]

    # Scene_9
    # grid = [
    #     [1, 3, 0, 1, 0, 0],
    #     [0, 2, 0, 0, 2, 0],
    #     [0, 0, 1, 0, 0, 1],
    #     [0, 0, 0, 0, 2, 0],
    #     [0, 1, 0, 4, 0, 0],
    #     [0, 0, 1, 0, 2, 0]
    # ]

    puzzle = SokobanIcePuzzle(grid)
    (robot_path, box_positions_path), steps = find_minimum_steps_solution(puzzle)

    if robot_path:
        visualize_solution_with_pygame(puzzle, robot_path, box_positions_path)
 