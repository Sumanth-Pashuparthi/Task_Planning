#Sokoban on Ice - BFS Approach
#Author: Kaushik,Keerthana,Sumanth,Tarun
import pygame
from collections import deque
from dataclasses import dataclass
from typing import List, Set, Tuple, Optional
import time
from datetime import datetime
import csv
import os

@dataclass
class GameState:
    robot_pos: Tuple[int, int]
    boxes: Set[Tuple[int, int]]
    parent: Optional['GameState'] = None
    move: Optional[str] = None
    
    def __eq__(self, other):
        return (self.robot_pos == other.robot_pos and 
                self.boxes == other.boxes)

    def __hash__(self):
        return hash((self.robot_pos, frozenset(self.boxes)))

class SokobanIce:
    def __init__(self):
        self.CELL_SIZE = 60
        self.PANEL_WIDTH = 400
        self.GRID_WIDTH = 6
        self.GRID_HEIGHT = 6
        self.walls = set()
        self.boxes = set()
        self.robot_pos = None
        self.goal_pos = None
        self.nodes_explored = 0
        self.elapsed_time = 0
        self.solution_length = 0
        pygame.init()
        self.setup_display()

    def setup_display(self):
        window_width = (self.GRID_WIDTH * self.CELL_SIZE) + self.PANEL_WIDTH
        window_height = max(self.GRID_HEIGHT * self.CELL_SIZE, 400)
        self.screen = pygame.display.set_mode((window_width, window_height))
        pygame.display.set_caption("Sokoban on Ice - BFS Edition")
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)

    def load_level(self, level: int):
        if level == 1:
            self.GRID_WIDTH = 7
            self.GRID_HEIGHT = 6
            self.walls = {(0,1), (3,1), (4,2), (2,5)}
            self.robot_pos = (0,0)
            self.boxes = {(3,4)}
            self.goal_pos = (2,2)
        elif level == 2:
            self.GRID_WIDTH = 8
            self.GRID_HEIGHT = 4
            self.walls = {(2,0), (6,2), (1,3), (4,3)}
            self.robot_pos = (0,3)
            self.goal_pos = (7,1)
        elif level == 3:
            self.GRID_WIDTH = 6
            self.GRID_HEIGHT = 6
            self.walls = {(0,0), (3,0), (2,2), (5,2), (1,4), (2,5)}
            self.robot_pos = (1,0)
            self.boxes = {(1,1), (4,1), (4,3), (4,5)}
            self.goal_pos = (3,4)
        self.setup_display()

    def is_valid_position(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        return (0 <= x < self.GRID_WIDTH and 
                0 <= y < self.GRID_HEIGHT and 
                pos not in self.walls)

    def slide_until_stop(self, start_pos: Tuple[int, int], direction: Tuple[int, int], 
                        boxes: Set[Tuple[int, int]]) -> Tuple[Tuple[int, int], Set[Tuple[int, int]]]:
        curr_x, curr_y = start_pos
        dx, dy = direction
        next_x = curr_x + dx
        next_y = curr_y + dy

        if not self.is_valid_position((next_x, next_y)):
            return start_pos, boxes

        new_boxes = boxes.copy()

        while self.is_valid_position((next_x, next_y)):
            hit_box = None
            for box in new_boxes:
                if (next_x, next_y) == box:
                    hit_box = box
                    break

            if hit_box:
                box_next_x = hit_box[0] + dx
                box_next_y = hit_box[1] + dy

                if not self.is_valid_position((box_next_x, box_next_y)) or \
                   (box_next_x, box_next_y) in new_boxes:
                    return (curr_x, curr_y), new_boxes

                box_x, box_y = hit_box
                while self.is_valid_position((box_x + dx, box_y + dy)) and \
                      (box_x + dx, box_y + dy) not in new_boxes:
                    box_x += dx
                    box_y += dy

                new_boxes.remove(hit_box)
                new_boxes.add((box_x, box_y))
                return (box_x - dx, box_y - dy), new_boxes

            curr_x, curr_y = next_x, next_y
            next_x += dx
            next_y += dy

        return (curr_x, curr_y), new_boxes

    def solve_bfs(self) -> List[GameState]:
        """BFS implementation for Sokoban on Ice"""
        print("\nStarting BFS search...")
        self.nodes_explored = 0
        start_time = time.perf_counter()
        
        queue = deque([GameState(self.robot_pos, self.boxes)])
        visited = {(self.robot_pos, frozenset(self.boxes))}
        
        directions = [
            ((0, -1), "UP"),
            ((1, 0), "RIGHT"),
            ((0, 1), "DOWN"),
            ((-1, 0), "LEFT")
        ]
        
        while queue:
            current = queue.popleft()
            self.nodes_explored += 1
            
            if current.robot_pos == self.goal_pos:
                path = []
                while current:
                    path.append(current)
                    current = current.parent
                path = path[::-1]
                
                self.elapsed_time = time.perf_counter() - start_time
                self.solution_length = len(path) - 1
                return path
            
            for (dx, dy), move_name in directions:
                robot_final, boxes_final = self.slide_until_stop(
                    current.robot_pos, (dx, dy), current.boxes)
                
                if robot_final == current.robot_pos:
                    continue
                    
                state_key = (robot_final, frozenset(boxes_final))
                if state_key in visited:
                    continue
                    
                visited.add(state_key)
                next_state = GameState(
                    robot_pos=robot_final,
                    boxes=boxes_final,
                    parent=current,
                    move=move_name
                )
                queue.append(next_state)
        
        self.elapsed_time = time.perf_counter() - start_time
        print("\nNo solution found!")
        return []

    def draw(self):
        """Draw the game state"""
        # Colors
        WHITE = (255, 255, 255)
        BLACK = (0, 0, 0)
        RED = (255, 0, 0)
        GREEN = (0, 255, 0)
        BLUE = (0, 0, 255)
        
        self.screen.fill((240, 248, 255))  # Light blue background
        
        # Draw info panel
        panel_x = self.GRID_WIDTH * self.CELL_SIZE
        pygame.draw.rect(self.screen, WHITE, 
                        (panel_x, 0, self.PANEL_WIDTH, self.screen.get_height()))
        
        # Draw game grid
        for row in range(self.GRID_HEIGHT):
            for col in range(self.GRID_WIDTH):
                pygame.draw.rect(self.screen, BLACK,
                            (col * self.CELL_SIZE, row * self.CELL_SIZE, 
                             self.CELL_SIZE, self.CELL_SIZE), 1)

        # Draw game elements
        for wall in self.walls:
            pygame.draw.rect(self.screen, BLACK,
                           (wall[0] * self.CELL_SIZE, wall[1] * self.CELL_SIZE,
                            self.CELL_SIZE, self.CELL_SIZE))
            
        if self.goal_pos:
            pygame.draw.rect(self.screen, GREEN,
                           (self.goal_pos[0] * self.CELL_SIZE, 
                            self.goal_pos[1] * self.CELL_SIZE,
                            self.CELL_SIZE, self.CELL_SIZE))
            
        for box in self.boxes:
            pygame.draw.rect(self.screen, BLUE,
                           (box[0] * self.CELL_SIZE, box[1] * self.CELL_SIZE,
                            self.CELL_SIZE, self.CELL_SIZE))
            
        if self.robot_pos:
            pygame.draw.rect(self.screen, RED,
                           (self.robot_pos[0] * self.CELL_SIZE, 
                            self.robot_pos[1] * self.CELL_SIZE,
                            self.CELL_SIZE, self.CELL_SIZE))
        
        # Draw stats
        title = self.font.render("Sokoban on Ice", True, BLACK)
        self.screen.blit(title, (panel_x + 20, 20))
        
        y_pos = 80
        stats = [
            f"Nodes explored: {self.nodes_explored}",
            f"Time: {self.elapsed_time:.3f}s",
            f"Solution length: {self.solution_length}",
            "",
            "Controls:",
            "SPACE - Solve puzzle",
            "R - Reset level"
        ]
        
        for stat in stats:
            text = self.small_font.render(stat, True, BLACK)
            self.screen.blit(text, (panel_x + 20, y_pos))
            y_pos += 30

        pygame.display.flip()

def save_metrics(level: int, solution_length: int, nodes: int, runtime: float):
    """Save metrics to CSV file"""
    filename = 'sokoban_metrics.csv'
    file_exists = os.path.isfile(filename)
    
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Level', 'Solution Length', 'Nodes Explored', 
                           'Runtime (s)', 'Timestamp'])
        writer.writerow([
            level,
            solution_length,
            nodes,
            f"{runtime:.3f}",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ])

def main():
    """Main game loop"""
    game = SokobanIce()
    print("\nAvailable levels:")
    print("1 - Basic level with one box")
    print("2 - Ice sliding challenge")
    print("3 - Multi-box puzzle")
    level_choice = int(input("Choose level (1-3): "))
    
    game.load_level(level_choice)
    solution = None
    solution_index = 0
    clock = pygame.time.Clock()
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    print("\nSolving puzzle...")
                    solution = game.solve_bfs()
                    solution_index = 0
                    
                    if solution:
                        print(f"Solution found! Length: {len(solution) - 1} moves")
                        print(f"Nodes explored: {game.nodes_explored}")
                        print(f"Time taken: {game.elapsed_time:.3f} seconds")
                        
                        save_metrics(level_choice, len(solution) - 1,
                                   game.nodes_explored, game.elapsed_time)
                        print("Metrics saved to sokoban_metrics.csv")
                    else:
                        print("No solution found!")
                
                elif event.key == pygame.K_r:
                    game.load_level(level_choice)
                    solution = None
                    print("\nLevel reset!")
        
        if solution and solution_index < len(solution):
            current_state = solution[solution_index]
            game.robot_pos = current_state.robot_pos
            game.boxes = current_state.boxes
            if current_state.move:
                print(f"Move {solution_index + 1}: {current_state.move}")
            solution_index += 1
            time.sleep(0.5)  # Animation delay
        
        game.draw()
        clock.tick(60)
    
    pygame.quit()

if __name__ == "__main__":
    main()