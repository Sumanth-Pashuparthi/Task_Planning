from z3 import *
import itertools
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from itertools import permutations
import argparse

def AtMostOne(literals):
    """Ensure at most one of the literals is True"""
    return And([Not(And(lit1, lit2)) 
               for lit1, lit2 in itertools.combinations(literals, 2)])

def ExactlyOne(literals):
    """Ensure exactly one of the literals is True"""
    return And(Or(literals), AtMostOne(literals))

class BlocksWorldSATPlanner:
    def __init__(self, blocks=['A', 'B', 'C']):
        self.blocks = blocks
        self.locations = blocks + ['table']
        
    def create_state_variables(self, timestep):
        """Create boolean variables for each possible block position at given timestep"""
        state_vars = {}
        
        # On(X,Y,t) variables - block X is on Y at time t
        for b1, b2 in itertools.product(self.blocks, self.locations):
            if b1 != b2:  # Block can't be on itself
                state_vars[f'on_{b1}_{b2}_{timestep}'] = Bool(f'on_{b1}_{b2}_{timestep}')
        
        # Clear(X,t) variables - nothing is on block X at time t
        for b in self.blocks:
            state_vars[f'clear_{b}_{timestep}'] = Bool(f'clear_{b}_{timestep}')
        
        return state_vars

    def add_state_constraints(self, vars, timestep):
        """Add basic state constraints for a given timestep"""
        # Each block must be on exactly one location
        for block in self.blocks:
            locations = [vars[f'on_{block}_{loc}_{timestep}'] 
                        for loc in self.locations if block != loc]
            self.solver.add(Or(locations))  # At least one location
            self.solver.add(AtMostOne(locations))  # At most one location
        
        # Clear block constraints and table is always clear
        self.solver.add(True)  # Table is always clear
        for block in self.blocks:
            clear_conditions = []
            for other in self.blocks:
                if other != block:
                    clear_conditions.append(Not(vars[f'on_{other}_{block}_{timestep}']))
            self.solver.add(vars[f'clear_{block}_{timestep}'] == And(clear_conditions))

    def add_move_constraints(self, vars_t, vars_t1, timestep):
        """Add constraints for valid moves between timesteps t and t+1"""
        moves = []
        
        for block in self.blocks:
            for from_loc in self.locations:
                for to_loc in self.locations:
                    if block != from_loc and block != to_loc and from_loc != to_loc:
                        # Basic preconditions
                        block_clear = vars_t[f'clear_{block}_{timestep}']
                        dest_clear = True if to_loc == 'table' else vars_t[f'clear_{to_loc}_{timestep}']
                        
                        # Record move
                        move = And(
                            vars_t[f'on_{block}_{from_loc}_{timestep}'],
                            vars_t1[f'on_{block}_{to_loc}_{timestep+1}']
                        )
                        moves.append(move)
                        
                        # Move implications
                        self.solver.add(Implies(move, And(
                            block_clear,  # Block must be clear to move
                            dest_clear,   # Destination must be clear
                            Not(vars_t1[f'on_{block}_{from_loc}_{timestep+1}']),  # Block leaves source
                            
                            # Other blocks stay in place
                            *[Implies(
                                vars_t[f'on_{other}_{loc}_{timestep}'],
                                vars_t1[f'on_{other}_{loc}_{timestep+1}']
                            ) for other in self.blocks for loc in self.locations 
                              if other != block and other != loc]
                        )))
        
        # At most one move can happen
        if len(moves) > 0:
            self.solver.add(AtMostOne(moves))
            
            # A move must happen if not at goal state
            goal_conditions = []
            for block, location in self.goal_state.items():
                goal_conditions.append(vars_t[f'on_{block}_{location}_{timestep}'])
            at_goal = And(goal_conditions)
            self.solver.add(Implies(Not(at_goal), Or(moves)))

    def add_frame_axioms(self, vars_t, vars_t1, timestep):
        """Add frame axioms - things that stay the same if no move affects them"""
        for block in self.blocks:
            # Clear state changes only when blocks move to or from a location
            clear_conditions = []
            for other in self.blocks:
                if other != block:
                    clear_conditions.append(Not(vars_t1[f'on_{other}_{block}_{timestep+1}']))
            self.solver.add(vars_t1[f'clear_{block}_{timestep+1}'] == And(clear_conditions))

    def check_goal_state(self, vars, timestep):
        """Check if current state matches goal state"""
        conditions = []
        for block, location in self.goal_state.items():
            conditions.append(vars[f'on_{block}_{location}_{timestep}'])
        return And(conditions)

    def solve(self, initial_state, goal_state, max_steps=5, verbose=True):
        """Solve blocks world problem"""
        # Store goal state for use in check_goal_state
        self.goal_state = goal_state
        
        if verbose:
            print(f"Initial state: {initial_state}")
            print(f"Goal state: {goal_state}")
        
        # Try increasing number of steps
        for steps in range(2, max_steps + 1):
            if verbose:
                print(f"\nTrying with {steps} steps...")
            solution = self.solve_with_steps(initial_state, goal_state, steps)
            if solution:
                return solution
        return None

    def solve_with_steps(self, initial_state, goal_state, num_steps):
        """Attempt to solve with given number of steps"""
        self.solver = Solver()
        
        # Create variables for each timestep
        vars_steps = [self.create_state_variables(t) for t in range(num_steps)]
        
        # Add constraints for each timestep
        for t in range(num_steps):
            self.add_state_constraints(vars_steps[t], t)
        
        # Add move constraints and frame axioms between timesteps
        for t in range(num_steps - 1):
            self.add_move_constraints(vars_steps[t], vars_steps[t+1], t)
            self.add_frame_axioms(vars_steps[t], vars_steps[t+1], t)
        
        # Set initial state
        for block, location in initial_state.items():
            self.solver.add(vars_steps[0][f'on_{block}_{location}_0'])
        
        # Set goal state
        for block, location in goal_state.items():
            self.solver.add(vars_steps[-1][f'on_{block}_{location}_{num_steps-1}'])
        
        # Check if solution exists
        if self.solver.check() == sat:
            model = self.solver.model()
            return self.extract_solution(model, vars_steps, num_steps)
        return None

    def validate_solution(self, solution, initial_state, goal_state):
        """Validate that the solution is correct"""
        if not solution:
            return False
            
        # Check initial and final states
        if solution[0] != initial_state:
            print("Initial state mismatch")
            return False
        if solution[-1] != goal_state:
            print("Goal state mismatch")
            return False
            
        # Check each move is valid
        for i in range(len(solution) - 1):
            current = solution[i]
            next_state = solution[i + 1]
            
            # Count number of blocks that moved
            moves = sum(1 for block in self.blocks if current[block] != next_state[block])
            if moves != 1:
                print(f"Invalid number of moves at step {i}")
                return False
            
            # Check move validity
            for block in self.blocks:
                if current[block] != next_state[block]:
                    # Check if block was clear
                    if any(b for b, loc in current.items() if loc == block):
                        print(f"Block {block} was not clear at step {i}")
                        return False
                    # Check if destination was clear
                    dest = next_state[block]
                    if dest != 'table' and any(b for b, loc in current.items() if loc == dest):
                        print(f"Destination {dest} was not clear at step {i}")
                        return False
        
        return True

    def extract_solution(self, model, vars_steps, num_steps):
        """Extract solution from model"""
        solution = []
        for t in range(num_steps):
            state = {}
            for block in self.blocks:
                for loc in self.locations:
                    if block != loc:
                        if is_true(model[vars_steps[t][f'on_{block}_{loc}_{t}']]):
                            state[block] = loc
            solution.append(state)
        return solution

def test_cases():
    """Return a list of test cases covering different Sussman anomaly scenarios"""
    return [
        # Classic Sussman Anomaly
        {
            "name": "Classic Sussman Anomaly",
            "initial": {'A': 'table', 'B': 'A', 'C': 'B'},
            "goal": {'A': 'B', 'B': 'C', 'C': 'table'},
            "description": "Classic case where C blocks B and B blocks A"
        },
        
        # Reverse Sussman Anomaly
        {
            "name": "Reverse Sussman Anomaly",
            "initial": {'C': 'table', 'B': 'C', 'A': 'B'},
            "goal": {'C': 'B', 'B': 'A', 'A': 'table'},
            "description": "Reverse of classic case"
        },
        
        # Cyclic Dependencies
        {
            "name": "Cyclic Dependencies",
            "initial": {'A': 'B', 'B': 'C', 'C': 'table'},
            "goal": {'C': 'B', 'B': 'A', 'A': 'table'},
            "description": "Requires breaking cyclic dependencies"
        },
        
        # Multiple Subgoal Interference
        {
            "name": "Multiple Subgoal Interference",
            "initial": {'A': 'C', 'B': 'table', 'C': 'table'},
            "goal": {'A': 'B', 'B': 'C', 'C': 'table'},
            "description": "Multiple subgoals interfere with each other"
        },
        
        # Double Stack to Single Stack
        {
            "name": "Double Stack to Single Stack",
            "initial": {'A': 'table', 'B': 'table', 'C': 'A'},
            "goal": {'A': 'B', 'B': 'C', 'C': 'table'},
            "description": "Merging two stacks into one"
        },
        
        # Single Stack to Double Stack
        {
            "name": "Single Stack to Double Stack",
            "initial": {'A': 'B', 'B': 'C', 'C': 'table'},
            "goal": {'A': 'table', 'B': 'table', 'C': 'A'},
            "description": "Splitting one stack into two"
        },
        
        # Table-Only to Stack
        {
            "name": "Table-Only to Stack",
            "initial": {'A': 'table', 'B': 'table', 'C': 'table'},
            "goal": {'A': 'B', 'B': 'C', 'C': 'table'},
            "description": "Building stack from all blocks on table"
        },
        
        # Stack to Table-Only
        {
            "name": "Stack to Table-Only",
            "initial": {'A': 'B', 'B': 'C', 'C': 'table'},
            "goal": {'A': 'table', 'B': 'table', 'C': 'table'},
            "description": "Dismantling stack to table"
        }
    ]

def generate_all_states():
    """Generate all possible valid block configurations"""
    blocks = ['A', 'B', 'C']
    states = []
    
    # Case 1: All blocks on table
    states.append({
        block: 'table' for block in blocks
    })
    
    # Case 2: One block on another, one on table
    for b1, b2 in permutations(blocks, 2):
        remaining = set(blocks) - {b1, b2}
        state = {
            b1: b2,
            b2: 'table',
            list(remaining)[0]: 'table'
        }
        states.append(state)
    
    # Case 3: One block on another which is on a third block
    for b1, b2, b3 in permutations(blocks, 3):
        state = {
            b1: b2,
            b2: b3,
            b3: 'table'
        }
        states.append(state)
    
    print(f"\nTotal valid states: {len(states)}")
    for i, state in enumerate(states, 1):
        print(f"State {i}: {state}")
    
    return states

def analyze_state_complexity(state):
    """Analyze complexity of a state configuration"""
    metrics = {
        'stack_height': 0,          # Maximum stack height
        'num_stacks': 0,           # Number of stacks (excluding table)
        'blocks_on_table': 0,      # Number of blocks directly on table
        'total_blocks': len(state)  # Total number of blocks
    }
    
    # Create stacks dictionary
    stacks = {'table': []}
    for block, location in state.items():
        if location == 'table':
            stacks['table'].append(block)
        else:
            if location not in stacks:
                stacks[location] = []
            stacks[location].append(block)
    
    # Calculate metrics
    metrics['blocks_on_table'] = len(stacks['table'])
    metrics['num_stacks'] = len(stacks) - 1  # Exclude table
    
    # Calculate maximum stack height
    def get_stack_height(base_block, visited=None):
        if visited is None:
            visited = set()
        if base_block in visited:
            return 0
        visited.add(base_block)
        height = 1
        if base_block in stacks:
            for block in stacks[base_block]:
                height = max(height, 1 + get_stack_height(block, visited))
        return height
    
    max_height = 0
    for block in state:
        if state[block] == 'table':
            height = get_stack_height(block)
            max_height = max(max_height, height)
    
    metrics['stack_height'] = max_height
    return metrics

def test_all_combinations(verbose=True):
    """Test SAT planner with all possible combinations of initial and goal states"""
    try:
        from tqdm import tqdm
        has_tqdm = True
    except ImportError:
        has_tqdm = False
        print("Install tqdm for progress bar visualization")
    
    planner = BlocksWorldSATPlanner()
    states = generate_all_states()
    total_combinations = len(states) * len(states)
    
    if verbose:
        print(f"Testing {len(states)} valid states as initial states")
        print(f"Testing against {len(states)} valid states as goal states")
        print(f"Total {total_combinations} combinations to test\n")
    
    results = {
        'total': 0,
        'success': 0,
        'failed': 0,
        'sussman_cases': 0,
        'sussman_solved': 0,
        'non_sussman_cases': 0,
        'non_sussman_solved': 0,
        'failed_cases': [],
        'success_metrics': {
            'initial_states': [],
            'goal_states': [],
            'num_steps': []
        },
        'failure_metrics': {
            'initial_states': [],
            'goal_states': []
        },
        'complexity_analysis': {
            'success': {
                'init_height': [],
                'goal_height': [],
                'init_stacks': [],
                'goal_stacks': [],
                'init_table_blocks': [],
                'goal_table_blocks': []
            },
            'failure': {
                'init_height': [],
                'goal_height': [],
                'init_stacks': [],
                'goal_stacks': [],
                'init_table_blocks': [],
                'goal_table_blocks': []
            }
        }
    }
    
    # Create progress bar
    if has_tqdm:
        pbar = tqdm(total=total_combinations, desc="Testing combinations", 
                   unit="test", ncols=80)
    
    try:
        for initial in states:
            for goal in states:
                results['total'] += 1
                if verbose:
                    print(f"\nTesting combination {results['total']}/{total_combinations}")
                    print(f"Initial: {initial}")
                    print(f"Goal: {goal}")
                
                # Analyze state complexity
                init_complexity = analyze_state_complexity(initial)
                goal_complexity = analyze_state_complexity(goal)
                
                # Check if this is a Sussman anomaly case
                anomalies = check_for_sussman_anomaly(initial, goal)
                is_sussman = len(anomalies) > 0
                
                if is_sussman:
                    results['sussman_cases'] += 1
                    if verbose:
                        print("Sussman Anomaly detected:")
                        for anomaly in anomalies:
                            print(f"• Block {anomaly['bottom_block']} needs to move to {anomaly['goal_location']}")
                            print(f"  but has block {anomaly['top_block']} on top.")
                else:
                    results['non_sussman_cases'] += 1
                
                solution = planner.solve(initial, goal, verbose=verbose)
                
                if solution:
                    # Store success metrics
                    results['success'] += 1
                    results['success_metrics']['initial_states'].append(initial)
                    results['success_metrics']['goal_states'].append(goal)
                    results['success_metrics']['num_steps'].append(len(solution))
                    
                    # Store complexity metrics for successful cases
                    results['complexity_analysis']['success']['init_height'].append(init_complexity['stack_height'])
                    results['complexity_analysis']['success']['goal_height'].append(goal_complexity['stack_height'])
                    results['complexity_analysis']['success']['init_stacks'].append(init_complexity['num_stacks'])
                    results['complexity_analysis']['success']['goal_stacks'].append(goal_complexity['num_stacks'])
                    results['complexity_analysis']['success']['init_table_blocks'].append(init_complexity['blocks_on_table'])
                    results['complexity_analysis']['success']['goal_table_blocks'].append(goal_complexity['blocks_on_table'])
                    
                    if is_sussman:
                        results['sussman_solved'] += 1
                    else:
                        results['non_sussman_solved'] += 1
                else:
                    # Store failure metrics
                    results['failed'] += 1
                    results['failure_metrics']['initial_states'].append(initial)
                    results['failure_metrics']['goal_states'].append(goal)
                    
                    # Store complexity metrics for failed cases
                    results['complexity_analysis']['failure']['init_height'].append(init_complexity['stack_height'])
                    results['complexity_analysis']['failure']['goal_height'].append(goal_complexity['stack_height'])
                    results['complexity_analysis']['failure']['init_stacks'].append(init_complexity['num_stacks'])
                    results['complexity_analysis']['failure']['goal_stacks'].append(goal_complexity['num_stacks'])
                    results['complexity_analysis']['failure']['init_table_blocks'].append(init_complexity['blocks_on_table'])
                    results['complexity_analysis']['failure']['goal_table_blocks'].append(goal_complexity['blocks_on_table'])
                    
                    results['failed_cases'].append({
                        'initial': initial,
                        'goal': goal,
                        'error': 'No solution found',
                        'is_sussman': is_sussman
                    })
                
                if has_tqdm:
                    # Update progress bar with success/failure info
                    if solution:
                        pbar.set_postfix(
                            success_rate=f"{results['success']/results['total']*100:.1f}%",
                            solved=results['success']
                        )
                    pbar.update(1)
                
    finally:
        if has_tqdm:
            pbar.close()
    
    # Always print final results summary
    print("\n=== Test Results ===")
    print(f"Total combinations tested: {results['total']}")
    print(f"Total successful: {results['success']} ({results['success']/results['total']*100:.1f}%)")
    print(f"Total failed: {results['failed']} ({results['failed']/results['total']*100:.1f}%)")
    
    print("\n=== Enhanced Analysis ===")
    
    # Analyze successful cases
    if results['success'] > 0:
        print("\nSuccessful Cases Analysis:")
        success_metrics = results['success_metrics']
        print(f"Average solution steps: {sum(success_metrics['num_steps'])/len(success_metrics['num_steps']):.1f}")
        print(f"Min steps: {min(success_metrics['num_steps'])}")
        print(f"Max steps: {max(success_metrics['num_steps'])}")
        
        # Analyze state complexity for successful cases
        success_complexity = results['complexity_analysis']['success']
        print("\nSuccessful Cases State Complexity:")
        print(f"Initial States:")
        print(f"  Avg stack height: {sum(success_complexity['init_height'])/len(success_complexity['init_height']):.1f}")
        print(f"  Avg num stacks: {sum(success_complexity['init_stacks'])/len(success_complexity['init_stacks']):.1f}")
        print(f"  Avg blocks on table: {sum(success_complexity['init_table_blocks'])/len(success_complexity['init_table_blocks']):.1f}")
        print(f"Goal States:")
        print(f"  Avg stack height: {sum(success_complexity['goal_height'])/len(success_complexity['goal_height']):.1f}")
        print(f"  Avg num stacks: {sum(success_complexity['goal_stacks'])/len(success_complexity['goal_stacks']):.1f}")
        print(f"  Avg blocks on table: {sum(success_complexity['goal_table_blocks'])/len(success_complexity['goal_table_blocks']):.1f}")
    
    # Analyze patterns in failed cases
    print("\nFailed Cases Patterns:")
    failed_patterns = {
        'init_to_goal_height_increase': 0,
        'init_to_goal_height_decrease': 0,
        'table_to_stack_moves': 0,
        'stack_to_table_moves': 0
    }
    
    for i, g in zip(results['failure_metrics']['initial_states'], 
                   results['failure_metrics']['goal_states']):
        i_metrics = analyze_state_complexity(i)
        g_metrics = analyze_state_complexity(g)
        
        if g_metrics['stack_height'] > i_metrics['stack_height']:
            failed_patterns['init_to_goal_height_increase'] += 1
        elif g_metrics['stack_height'] < i_metrics['stack_height']:
            failed_patterns['init_to_goal_height_decrease'] += 1
            
        if g_metrics['blocks_on_table'] < i_metrics['blocks_on_table']:
            failed_patterns['table_to_stack_moves'] += 1
        elif g_metrics['blocks_on_table'] > i_metrics['blocks_on_table']:
            failed_patterns['stack_to_table_moves'] += 1
    
    print("Common patterns in failed cases:")
    for pattern, count in failed_patterns.items():
        if count > 0:
            print(f"  {pattern}: {count} cases ({count/results['failed']*100:.1f}%)")
    
    return results

def check_for_sussman_anomaly(initial_state, goal_state):
    """Check for Sussman anomaly in initial state"""
    anomalies = []
    for block in initial_state:
        # If block needs to move (different in goal state)
        if initial_state[block] != goal_state[block]:
            # Check if it's blocked by another block
            blockers = [b for b, loc in initial_state.items() 
                       if loc == block]
            if blockers:
                for blocker in blockers:
                    anomalies.append({
                        'bottom_block': block,
                        'top_block': blocker,
                        'current_location': initial_state[block],
                        'goal_location': goal_state[block]
                    })
    return anomalies

class ConfigurationWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Blocks World Configuration")
        self.root.minsize(800, 600)
        
        # Create main frame
        self.main_frame = ttk.Frame(root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create left frame for configuration
        self.config_frame = ttk.Frame(self.main_frame)
        self.config_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        
        # Initial state frame
        self.init_frame = ttk.LabelFrame(self.config_frame, text="Initial State", padding="5")
        self.init_frame.pack(fill=tk.X, pady=5)
        
        # Goal state frame
        self.goal_frame = ttk.LabelFrame(self.config_frame, text="Goal State", padding="5")
        self.goal_frame.pack(fill=tk.X, pady=5)
        
        # Create configuration dropdowns
        self.blocks = ['A', 'B', 'C']
        self.locations = ['table'] + self.blocks
        self.init_vars = {}
        self.goal_vars = {}
        
        # Create initial state dropdowns
        for i, block in enumerate(self.blocks):
            ttk.Label(self.init_frame, text=f"Block {block}:").grid(row=i, column=0, padx=5, pady=2)
            var = tk.StringVar(value='table')
            var.trace('w', lambda *args: self.update_visualization())
            self.init_vars[block] = var
            combo = ttk.Combobox(self.init_frame, textvariable=var, values=[loc for loc in self.locations if loc != block],
                               state='readonly', width=10)
            combo.grid(row=i, column=1, padx=5, pady=2)
        
        # Create goal state dropdowns
        for i, block in enumerate(self.blocks):
            ttk.Label(self.goal_frame, text=f"Block {block}:").grid(row=i, column=0, padx=5, pady=2)
            var = tk.StringVar(value='table')
            var.trace('w', lambda *args: self.update_visualization())
            self.goal_vars[block] = var
            combo = ttk.Combobox(self.goal_frame, textvariable=var, values=[loc for loc in self.locations if loc != block],
                               state='readonly', width=10)
            combo.grid(row=i, column=1, padx=5, pady=2)
        
        # Button frame
        button_frame = ttk.Frame(self.config_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        # Solve button
        self.solve_button = ttk.Button(button_frame, text="Solve", command=self.solve)
        self.solve_button.pack(side=tk.LEFT, padx=5)
        
        # Show anomalies button
        self.anomalies_button = ttk.Button(button_frame, text="Show All Sussman Anomalies", 
                                         command=self.show_anomalies)
        self.anomalies_button.pack(side=tk.LEFT, padx=5)
        
        # Create visualization frame
        self.viz_frame = ttk.LabelFrame(self.main_frame, text="Current Configuration", padding="10")
        self.viz_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        # Create matplotlib figure
        self.fig = plt.figure(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize visualization
        self.update_visualization()

    def update_visualization(self):
        """Update the visualization of current configurations"""
        self.fig.clear()
        
        # Create subplots
        ax_init = self.fig.add_subplot(121)
        ax_goal = self.fig.add_subplot(122)
        
        # Get current states
        initial_state = {block: var.get() for block, var in self.init_vars.items()}
        goal_state = {block: var.get() for block, var in self.goal_vars.items()}
        
        # Visualize states
        self.visualize_state(initial_state, ax_init, "Initial State")
        self.visualize_state(goal_state, ax_goal, "Goal State")
        
        plt.tight_layout()
        self.canvas.draw()

    def visualize_state(self, state, ax, title):
        """Visualize a single state"""
        # Create stacks dictionary
        stacks = {'table': []}
        for block, location in state.items():
            if location == 'table':
                stacks['table'].append(block)
            else:
                if location not in stacks:
                    stacks[location] = []
                stacks[location].append(block)
        
        # Draw blocks
        block_width = 0.6
        block_height = block_width
        spacing = 0.2
        table_y = 0
        
        # Draw table
        ax.plot([-0.5, 2.5], [table_y, table_y], 'k-', linewidth=2)
        
        # Draw blocks
        x_pos = 0
        processed_blocks = set()
        
        def draw_stack(base_block, x, y):
            if base_block in processed_blocks:
                return y
            
            rect = plt.Rectangle((x, y), block_width, block_height,
                               facecolor='lightblue',
                               edgecolor='black')
            ax.add_patch(rect)
            ax.text(x + block_width/2, y + block_height/2, base_block,
                   ha='center', va='center')
            
            processed_blocks.add(base_block)
            
            if base_block in stacks:
                for block in stacks[base_block]:
                    y = draw_stack(block, x, y + block_height + 0.1)
            return y
        
        # Draw blocks on table
        for block in sorted(stacks['table']):  # Sort for consistent ordering
            draw_stack(block, x_pos, table_y)
            x_pos += block_width + spacing
        
        # Draw remaining blocks
        for block in sorted(state):  # Sort for consistent ordering
            if block not in processed_blocks:
                draw_stack(block, x_pos, table_y)
                x_pos += block_width + spacing
        
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-0.5, 2.5)
        ax.axis('equal')
        ax.axis('off')
        ax.set_title(title)

    def solve(self):
        initial_state = {block: var.get() for block, var in self.init_vars.items()}
        goal_state = {block: var.get() for block, var in self.goal_vars.items()}
        SolutionWindow(initial_state, goal_state)

    def show_anomalies(self):
        AnomalyWindow(self)

class AnomalyWindow:
    def __init__(self, parent):
        self.parent = parent
        self.window = tk.Toplevel()
        self.window.title("Sussman Anomaly Cases")
        self.window.minsize(1200, 600)
        
        # Create main frame
        main_frame = ttk.Frame(self.window, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Add title
        title = ttk.Label(main_frame, 
                         text="Click on any case to solve that configuration",
                         font=('Arial', 12, 'bold'))
        title.pack(pady=10)
        
        # Create frame for two columns
        columns_frame = ttk.Frame(main_frame)
        columns_frame.pack(fill=tk.BOTH, expand=True, padx=5)
        
        # Create left and right columns
        self.left_frame = ttk.Frame(columns_frame)
        self.right_frame = ttk.Frame(columns_frame)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        # Show all cases
        self.show_anomaly_cases()
        
    def show_anomaly_cases(self):
        cases = test_cases()
        mid_point = len(cases) // 2
        
        # Split cases between columns
        for i, case in enumerate(cases):
            # Choose which frame to put the case in
            parent_frame = self.left_frame if i < mid_point else self.right_frame
            
            # Create frame for each case
            case_frame = ttk.LabelFrame(parent_frame, text=case["name"], padding="10")
            case_frame.pack(fill=tk.X, pady=5)
            
            # Add description
            desc_label = ttk.Label(case_frame, text=case["description"], 
                                 wraplength=500, justify=tk.LEFT)
            desc_label.pack(pady=(0, 5))
            
            # Add state information in a more compact format
            states_text = (f"Initial: {', '.join([f'{k}→{v}' for k, v in case['initial'].items()])}\n"
                         f"Goal: {', '.join([f'{k}→{v}' for k, v in case['goal'].items()])}")
            states_label = ttk.Label(case_frame, text=states_text, 
                                   wraplength=500, justify=tk.LEFT)
            states_label.pack(pady=5)
            
            # Add solve button
            solve_button = ttk.Button(case_frame, text="Solve This Case",
                                    command=lambda i=case["initial"], g=case["goal"]: 
                                    self.solve_case(i, g))
            solve_button.pack()
            
            # Add separator except for last item in each column
            if (i < mid_point - 1) or (i < len(cases) - 1 and i >= mid_point):
                ttk.Separator(parent_frame, orient='horizontal').pack(fill='x', pady=10)

    def solve_case(self, initial_state, goal_state):
        # Set the values in the parent window's dropdowns
        for block, location in initial_state.items():
            self.parent.init_vars[block].set(location)
        for block, location in goal_state.items():
            self.parent.goal_vars[block].set(location)
        
        # Create solution window
        SolutionWindow(initial_state, goal_state)

class SolutionWindow:
    def __init__(self, initial_state, goal_state):
        self.window = tk.Toplevel()
        self.window.title("Solution Steps")
        
        # Set minimum window size
        self.window.minsize(1200, 800)
        
        # Create planner and solve
        self.planner = BlocksWorldSATPlanner()
        
        # Create main frame
        self.main_frame = ttk.Frame(self.window, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create frame for text box
        self.text_frame = ttk.LabelFrame(self.main_frame, text="Sussman Anomaly Analysis", padding="5")
        self.text_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Create text box for anomaly explanation
        self.text_box = tk.Text(self.text_frame, height=6, width=80, wrap=tk.WORD)
        self.text_box.pack(padx=5, pady=5, fill=tk.X)
        
        # Check if initial and goal states are the same
        if initial_state == goal_state:
            self.text_box.insert(tk.END, "SAME CONFIGURATION!\n\n")
        
        # Create frame for visualization
        self.viz_frame = ttk.LabelFrame(self.main_frame, text="Solution Steps", padding="5")
        self.viz_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Check for Sussman anomaly
        anomalies = self.check_sussman_anomaly(initial_state, goal_state)
        if anomalies:
            self.text_box.insert(tk.END, "SUSSMAN ANOMALY DETECTED!\n\n")
            for anomaly in anomalies:
                self.text_box.insert(tk.END, 
                    f" Block {anomaly['bottom_block']} needs to move to {anomaly['goal_location']}\n"
                    f"  but has block {anomaly['top_block']} on top.\n"
                    f"  Fix: Move {anomaly['top_block']} to table first.\n\n")
        else:
            if initial_state != goal_state:  # Only show if not same configuration
                self.text_box.insert(tk.END, "No Sussman Anomaly detected.\n")
        
        # Solve
        self.solution = self.planner.solve(initial_state, goal_state)
        
        if not self.solution:
            self.text_box.configure(state='normal')
            self.text_box.insert(tk.END, "\nNo solution found!")
            self.text_box.configure(state='disabled')
            return
        
        # Create canvas for matplotlib
        self.fig = plt.figure(figsize=(12, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Display solution
        self.display_solution(initial_state, goal_state)

    def check_sussman_anomaly(self, initial_state, goal_state):
        """Check for Sussman anomaly in initial state"""
        anomalies = []
        for block in initial_state:
            # If block needs to move (different in goal state)
            if initial_state[block] != goal_state[block]:
                # Check if it's blocked by another block
                blockers = [b for b, loc in initial_state.items() 
                          if loc == block]
                if blockers:
                    for blocker in blockers:
                        anomalies.append({
                            'bottom_block': block,
                            'top_block': blocker,
                            'current_location': initial_state[block],
                            'goal_location': goal_state[block]
                        })
        return anomalies

    def display_solution(self, initial_state, goal_state):
        """Display the solution steps"""
        num_steps = len(self.solution)
        rows = (num_steps + 3) // 2  # +2 for initial and goal states
        cols = 2
        
        # Clear figure
        self.fig.clear()
        
        # Plot initial and goal states at the top
        ax_init = plt.subplot2grid((rows, cols), (0, 0))
        ax_goal = plt.subplot2grid((rows, cols), (0, 1))
        
        self.visualize_state(initial_state, ax_init, "Initial State")
        self.visualize_state(goal_state, ax_goal, "Goal State")
        
        # Plot solution steps
        for i, state in enumerate(self.solution):
            row = (i + 2) // 2
            col = (i + 2) % 2
            ax = plt.subplot2grid((rows, cols), (row, col))
            
            title = f"Step {i}"
            # Check for Sussman anomaly
            if i < len(self.solution) - 1:
                next_state = self.solution[i + 1]
                if self.is_sussman_fix(state, next_state):
                    title += "\n(Fixing Sussman Anomaly)"
                    ax.set_title(title, color='red')
                else:
                    ax.set_title(title)
            else:
                ax.set_title(title)
            
            self.visualize_state(state, ax, "")
            
            # Add move description
            if i < len(self.solution) - 1:
                next_state = self.solution[i + 1]
                moves = []
                for block in self.planner.blocks:
                    if state[block] != next_state[block]:
                        moves.append(f"Move {block}: {state[block]} → {next_state[block]}")
                if moves:
                    move_text = '\n'.join(moves)
                    ax.text(0.5, -0.2, move_text,
                           ha='center', va='top',
                           transform=ax.transAxes,
                           fontsize=8,
                           bbox=dict(facecolor='lightyellow', 
                                    alpha=0.5,
                                    edgecolor='gray'))
        
        plt.subplots_adjust(hspace=0.8, wspace=0.3)
        self.canvas.draw()

    def visualize_state(self, state, ax, title):
        """Visualize a single state"""
        # Create stacks dictionary
        stacks = {'table': []}
        for block, location in state.items():
            if location == 'table':
                stacks['table'].append(block)
            else:
                if location not in stacks:
                    stacks[location] = []
                stacks[location].append(block)
        
        # Draw blocks
        block_width = 0.6
        block_height = block_width
        spacing = 0.2
        table_y = 0
        
        # Draw table
        ax.plot([-0.5, 2.5], [table_y, table_y], 'k-', linewidth=2)
        
        # Draw blocks
        x_pos = 0
        processed_blocks = set()
        
        def draw_stack(base_block, x, y):
            if base_block in processed_blocks:
                return y
            
            rect = plt.Rectangle((x, y), block_width, block_height,
                               facecolor='lightblue',
                               edgecolor='black')
            ax.add_patch(rect)
            ax.text(x + block_width/2, y + block_height/2, base_block,
                   ha='center', va='center')
            
            processed_blocks.add(base_block)
            
            if base_block in stacks:
                for block in stacks[base_block]:
                    y = draw_stack(block, x, y + block_height + 0.1)
            return y
        
        # Draw blocks on table
        for block in stacks['table']:
            draw_stack(block, x_pos, table_y)
            x_pos += block_width + spacing
        
        # Draw remaining blocks
        for block in state:
            if block not in processed_blocks:
                draw_stack(block, x_pos, table_y)
                x_pos += block_width + spacing
        
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-0.5, 2.5)
        ax.axis('equal')
        ax.axis('off')
        if title:
            ax.set_title(title)

    def is_sussman_fix(self, current_state, next_state):
        """Check if this move is fixing a Sussman anomaly"""
        for block in current_state:
            # Check if a block that was on another block moves to table
            if (current_state[block] != 'table' and 
                next_state[block] == 'table' and 
                any(b for b, loc in current_state.items() if loc == block)):
                # Add explanation to text box
                self.text_box.configure(state='normal')
                self.text_box.insert(tk.END, 
                    f"\nFixing Sussman Anomaly:\n"
                    f"• Moving block {block} to table to unblock the block below it.\n")
                self.text_box.configure(state='disabled')
                return True
        return False

def main():
    """Main function to run the GUI or test mode with command-line arguments"""
    # Create argument parser
    parser = argparse.ArgumentParser(description='Blocks World SAT Planner')
    
    # Add arguments
    parser.add_argument('--mode', type=str, default='gui',
                      choices=['gui', 'test'],
                      help='Mode to run: gui or test')
    
    parser.add_argument('--verbose', action='store_true',
                      help='Enable verbose output')
    
    # Parse arguments
    args = parser.parse_args()
    
    if args.mode == 'test':
        # Run comprehensive tests
        test_all_combinations(verbose=args.verbose)
    else:
        # Run GUI (default)
        root = tk.Tk()
        app = ConfigurationWindow(root)
        root.mainloop()

if __name__ == "__main__":
    main()
