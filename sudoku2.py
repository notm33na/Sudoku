import numpy as np
import random
import copy
import time
import matplotlib.pyplot as plt
from collections import deque
from typing import List, Tuple, Dict, Set
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os
import pandas as pd
from tqdm import tqdm


# for core funcs
class Sudoku:
    def __init__(self, grid=None):
        if grid is None:
            self.grid = np.zeros((9, 9), dtype=int)
        else:
            self.grid = np.array(grid, dtype=int)

        self.fixed_cells = set()
        for i in range(9):
            for j in range(9):
                if self.grid[i, j] != 0:
                    self.fixed_cells.add((i, j))

        # game play
        self.user_entries = set()
        self.notes = {}
        self.history = []

    def copy(self):
        new_sudoku = Sudoku(self.grid.copy())
        new_sudoku.fixed_cells = self.fixed_cells.copy()
        new_sudoku.user_entries = self.user_entries.copy()
        new_sudoku.notes = copy.deepcopy(self.notes)
        new_sudoku.history = copy.deepcopy(self.history)
        return new_sudoku

    def is_valid(self) -> bool:

        for row in range(9):
            row_vals = [val for val in self.grid[row] if val != 0]
            if len(row_vals) != len(set(row_vals)):
                return False

        for col in range(9):
            col_vals = [val for val in self.grid[:, col] if val != 0]
            if len(col_vals) != len(set(col_vals)):
                return False

        for block_row in range(3):
            for block_col in range(3):
                block = self.grid[
                    block_row * 3 : (block_row + 1) * 3,
                    block_col * 3 : (block_col + 1) * 3,
                ]
                block_vals = [val for val in block.flatten() if val != 0]
                if len(block_vals) != len(set(block_vals)):
                    return False

        return True

    def is_complete(self) -> bool:
        return 0 not in self.grid

    def is_solved(self) -> bool:
        if not self.is_complete():
            return False

        for i in range(9):
            if set(self.grid[i]) != set(range(1, 10)):
                return False
            if set(self.grid[:, i]) != set(range(1, 10)):
                return False

            block_row, block_col = divmod(i, 3)
            block = self.grid[
                block_row * 3 : (block_row + 1) * 3, block_col * 3 : (block_col + 1) * 3
            ]
            if set(block.flatten()) != set(range(1, 10)):
                return False

        return True

    def get_possible_values(self, row: int, col: int) -> Set[int]:
        if self.grid[row, col] != 0:
            return {self.grid[row, col]}

        used_values = set()
        used_values.update(self.grid[row])
        used_values.update(self.grid[:, col])

        block_row, block_col = 3 * (row // 3), 3 * (col // 3)
        block = self.grid[block_row : block_row + 3, block_col : block_col + 3]
        used_values.update(block.flatten())

        if 0 in used_values:
            used_values.remove(0)

        return set(range(1, 10)) - used_values

    def count_violations(self) -> int:
        violations = 0

        for row in range(9):
            values = [v for v in self.grid[row] if v != 0]
            violations += len(values) - len(set(values))

        for col in range(9):
            values = [v for v in self.grid[:, col] if v != 0]
            violations += len(values) - len(set(values))

        for block_row in range(3):
            for block_col in range(3):
                block = self.grid[
                    block_row * 3 : (block_row + 1) * 3,
                    block_col * 3 : (block_col + 1) * 3,
                ]
                values = [v for v in block.flatten() if v != 0]
                violations += len(values) - len(set(values))

        return violations

    def get_empty_cells(self) -> List[Tuple[int, int]]:
        return [(i, j) for i in range(9) for j in range(9) if self.grid[i, j] == 0]

    def backtracking_solver(self) -> bool:
        grid_copy = self.grid.copy()
        result = self._backtrack(0, 0)

        if not result:
            self.grid = grid_copy
        return result

    def _backtrack(self, row: int, col: int) -> bool:
        if col == 9:
            row += 1
            col = 0
            if row == 9:
                return True

        if self.grid[row, col] != 0:
            return self._backtrack(row, col + 1)

        for val in range(1, 10):
            self.grid[row, col] = val
            if self.is_valid():
                if self._backtrack(row, col + 1):
                    return True
            self.grid[row, col] = 0

        return False

    def get_solution_count(self, limit: int = 2) -> int:
        self.solution_count = 0
        grid_copy = self.grid.copy()
        self._count_solutions(0, 0, limit)
        self.grid = grid_copy
        return self.solution_count

    def _count_solutions(self, row: int, col: int, limit: int) -> None:
        if self.solution_count >= limit:
            return

        while row < 9 and self.grid[row, col] != 0:
            col += 1
            if col == 9:
                row += 1
                col = 0

        if row == 9:
            self.solution_count += 1
            return

        for val in range(1, 10):
            self.grid[row, col] = val
            if self.is_valid():
                self._count_solutions(row, col, limit)
            self.grid[row, col] = 0

            if self.solution_count >= limit:
                return

    def print_grid(self):
        print("┌───────┬───────┬───────┐")
        for i in range(9):
            print("│", end=" ")
            for j in range(9):
                print(self.grid[i, j] if self.grid[i, j] != 0 else ".", end=" ")
                if j % 3 == 2 and j < 8:
                    print("│", end=" ")
            print("│")
            if i % 3 == 2 and i < 8:
                print("├───────┼───────┼───────┤")
        print("└───────┴───────┴───────┘")

    # Game play
    def make_move(self, row: int, col: int, value: int) -> bool:
        if (row, col) in self.fixed_cells:
            return False

        # Saving current state for undo
        self.history.append(self.copy())
        if len(self.history) > 100:
            self.history.pop(0)

        self.grid[row, col] = value
        self.user_entries.add((row, col))
        return True

    def undo_move(self) -> bool:
        if not self.history:
            return False

        prev_state = self.history.pop()
        self.grid = prev_state.grid.copy()
        self.user_entries = prev_state.user_entries.copy()
        self.notes = copy.deepcopy(prev_state.notes)
        return True

    def get_incorrect_cells(self) -> Set[Tuple[int, int]]:
        incorrect = set()

        for row in range(9):
            for col in range(9):
                if (row, col) in self.fixed_cells:
                    continue

                if self.grid[row, col] != 0:
                    temp = self.grid[row, col]
                    self.grid[row, col] = 0
                    possible = self.get_possible_values(row, col)
                    self.grid[row, col] = temp

                    if temp not in possible:
                        incorrect.add((row, col))

        return incorrect

    def get_hint(self) -> Tuple[int, int, int]:
        empty_cells = self.get_empty_cells()
        if not empty_cells:
            return (-1, -1, -1)

        # minimum remaining value
        best_cell = None
        min_possibilities = 10

        for row, col in empty_cells:
            possibilities = self.get_possible_values(row, col)
            if len(possibilities) < min_possibilities:
                min_possibilities = len(possibilities)
                best_cell = (row, col, random.choice(list(possibilities)))
                if min_possibilities == 1:
                    break

        return best_cell

    def generate_notes(self):
        self.notes = {}
        for row in range(9):
            for col in range(9):
                if self.grid[row, col] == 0:
                    self.notes[(row, col)] = self.get_possible_values(row, col)

    def restart_game(self):
        for row in range(9):
            for col in range(9):
                if (row, col) not in self.fixed_cells:
                    self.grid[row, col] = 0
        self.user_entries = set()
        self.notes = {}
        self.history = []


# puzzle generator
class SudokuGeneratorGA:
    # puzzle generator with difficulty control

    def __init__(self, difficulty="medium"):
        self.difficulty = difficulty
        self.difficulty_params = {
            "easy": {
                "min_clues": 36,
                "max_clues": 45,
                "population_size": 50,
                "max_generations": 50,
            },
            "medium": {
                "min_clues": 28,
                "max_clues": 35,
                "population_size": 80,
                "max_generations": 80,
            },
            "hard": {
                "min_clues": 22,
                "max_clues": 27,
                "population_size": 120,
                "max_generations": 120,
            },
            "expert": {
                "min_clues": 17,
                "max_clues": 21,
                "population_size": 150,
                "max_generations": 150,
            },
        }

        params = self.difficulty_params[difficulty]
        self.population_size = params["population_size"]
        self.max_generations = params["max_generations"]
        self.min_clues = params["min_clues"]
        self.max_clues = params["max_clues"]

        self.mutation_rate = 0.25
        self.elite_size = max(3, self.population_size // 20)
        self.tournament_size = 5
        self.fitness_cache = {}

        # Tracking
        self.best_fitness_history = []
        self.avg_fitness_history = []

    def generate_puzzle(self) -> Sudoku:

        # initial population of complete solutions
        population = [self._generate_solution() for _ in range(self.population_size)]

        for generation in tqdm(range(self.max_generations), desc="Generating puzzle"):

            fitnesses = [self._calculate_fitness(ind) for ind in population]

            # Track progress
            best_idx = np.argmax(fitnesses)
            self.best_fitness_history.append(fitnesses[best_idx])
            self.avg_fitness_history.append(np.mean(fitnesses))

            # valid puzzle?
            if fitnesses[best_idx] == 1.0:
                break

            # new population
            new_population = []

            # Elitism
            sorted_indices = np.argsort(fitnesses)[::-1]
            for i in range(min(self.elite_size, len(population))):
                new_population.append(population[sorted_indices[i]].copy())

            # Fill rest of population
            while len(new_population) < self.population_size:
                # Selection
                parent1 = self._tournament_selection(population, fitnesses)
                parent2 = self._tournament_selection(population, fitnesses)

                # Crossover
                child = self._safe_crossover(parent1, parent2)

                # Mutation - maintains validity
                self._safe_mutate(child)

                new_population.append(child)

            population = new_population

        # Return best individual after removing numbers
        fitnesses = [self._calculate_fitness(ind) for ind in population]
        best_idx = np.argmax(fitnesses)
        return self._remove_numbers(population[best_idx])

    def _generate_solution(self) -> Sudoku:

        while True:
            sudoku = Sudoku()

            # Fill diagonal blocks first (they are independent)
            for block in range(3):
                values = random.sample(range(1, 10), 9)
                row_start = block * 3
                col_start = block * 3
                for i in range(3):
                    for j in range(3):
                        sudoku.grid[row_start + i, col_start + j] = values.pop()
                        sudoku.fixed_cells.add((row_start + i, col_start + j))

            # Solve the rest using optimized backtracking
            if self._optimized_backtrack(sudoku):
                return sudoku

    def _safe_crossover(self, parent1: Sudoku, parent2: Sudoku) -> Sudoku:

        child = Sudoku()

        # Inherit fixed cells that both parents agree on
        common_fixed = parent1.fixed_cells & parent2.fixed_cells
        for row, col in common_fixed:
            child.grid[row, col] = parent1.grid[row, col]
            child.fixed_cells.add((row, col))

        # For remaining cells, randomly choose from parents
        for row in range(9):
            for col in range(9):
                if (row, col) not in common_fixed:
                    if random.random() < 0.5 and (row, col) in parent1.fixed_cells:
                        child.grid[row, col] = parent1.grid[row, col]
                        child.fixed_cells.add((row, col))
                    elif (row, col) in parent2.fixed_cells:
                        child.grid[row, col] = parent2.grid[row, col]
                        child.fixed_cells.add((row, col))

        # Now solve the puzzle to fill in the empty cells
        if not self._optimized_backtrack(child):
            # If we can't solve it, return a random parent
            return random.choice([parent1.copy(), parent2.copy()])

        return child

    def _safe_mutate(self, sudoku: Sudoku):

        if random.random() > self.mutation_rate:
            return

        # Choose mutation type (add or remove clue)
        if random.random() < 0.5 and len(sudoku.fixed_cells) > self.min_clues:
            # Remove a random clue
            fixed = random.choice(list(sudoku.fixed_cells))
            original = sudoku.grid[fixed]
            sudoku.grid[fixed] = 0
            sudoku.fixed_cells.remove(fixed)

            if not self._has_unique_solution(sudoku):
                # Revert if invalid
                sudoku.grid[fixed] = original
                sudoku.fixed_cells.add(fixed)
        elif len(sudoku.fixed_cells) < self.max_clues:
            # Add a random necessary clue
            empty = [
                (i, j) for i in range(9) for j in range(9) if sudoku.grid[i, j] == 0
            ]
            if empty:
                cell = random.choice(empty)
                solution = sudoku.copy()
                self._optimized_backtrack(solution)
                sudoku.grid[cell] = solution.grid[cell]
                sudoku.fixed_cells.add(cell)

    def _optimized_backtrack(self, sudoku: Sudoku) -> bool:
        # mrv
        empty_cells = sudoku.get_empty_cells()
        if not empty_cells:
            return True

        empty_cells.sort(key=lambda cell: len(sudoku.get_possible_values(*cell)))
        row, col = empty_cells[0]

        # Try values in random order
        for val in random.sample(
            list(sudoku.get_possible_values(row, col)),
            len(sudoku.get_possible_values(row, col)),
        ):
            sudoku.grid[row, col] = val
            if self._optimized_backtrack(sudoku):
                return True
            sudoku.grid[row, col] = 0

        return False

    def _calculate_fitness(self, sudoku: Sudoku) -> float:

        # Check basic validity
        if not sudoku.is_valid():
            return 0.0

        clue_count = np.sum(sudoku.grid != 0)

        # Check clue count range
        if clue_count < self.min_clues or clue_count > self.max_clues:
            return 0.0

        # Check uniqueness
        if not self._has_unique_solution(sudoku):
            return 0.0

        # Calculate fine-grained fitness
        target_clues = (self.min_clues + self.max_clues) / 2
        clue_fitness = 1.0 - min(
            1.0, abs(clue_count - target_clues) / (self.max_clues - self.min_clues)
        )

        # Add penalty for difficulty (more empty cells = harder)
        difficulty_factor = 1.0 - (clue_count - self.min_clues) / (
            self.max_clues - self.min_clues
        )

        return 0.7 * clue_fitness + 0.3 * difficulty_factor

    def _remove_numbers(self, solution: Sudoku) -> Sudoku:

        puzzle = solution.copy()
        puzzle.fixed_cells = set((i, j) for i in range(9) for j in range(9))

        target_clues = random.randint(self.min_clues, self.max_clues)
        cells_to_remove = 81 - target_clues

        # Get all positions in random order
        positions = [(i, j) for i in range(9) for j in range(9)]
        random.shuffle(positions)

        removed = 0
        for row, col in positions:
            if removed >= cells_to_remove:
                break

            if puzzle.grid[row, col] == 0:
                continue

            # Save
            original = puzzle.grid[row, col]
            puzzle.grid[row, col] = 0
            puzzle.fixed_cells.remove((row, col))

            # Check if exactly one solution
            if not self._has_unique_solution(puzzle):
                # If not, put the number back
                puzzle.grid[row, col] = original
                puzzle.fixed_cells.add((row, col))
            else:
                removed += 1

        return puzzle

    def _has_unique_solution(self, sudoku: Sudoku) -> bool:

        # Make a copy
        temp = sudoku.copy()

        # Count up to 2 solutions
        solution_count = 0

        def _count_solutions(s):
            nonlocal solution_count
            if solution_count >= 2:
                return

            empty = s.get_empty_cells()
            if not empty:
                solution_count += 1
                return

            row, col = min(empty, key=lambda cell: len(s.get_possible_values(*cell)))
            for val in s.get_possible_values(row, col):
                s.grid[row, col] = val
                _count_solutions(s)
                s.grid[row, col] = 0
                if solution_count >= 2:
                    return

        _count_solutions(temp)
        return solution_count == 1

    def _tournament_selection(self, population, fitnesses):

        tournament = random.sample(range(len(population)), self.tournament_size)
        best = tournament[0]
        for idx in tournament[1:]:
            if fitnesses[idx] > fitnesses[best]:
                best = idx
        return population[best]


class SudokuCSP:
    # csp with ac-3 for solving

    def __init__(self, puzzle: Sudoku):
        self.puzzle = puzzle.copy()
        self.domains = {}
        self.arcs = set()
        self.neighbors = {}

        # First build the constraint graph
        self._build_constraint_graph()

        # Then initialize domains with forward checking
        self._initialize_domains()

    def _build_constraint_graph(self):

        for row in range(9):
            for col in range(9):
                var = (row, col)
                self.neighbors[var] = set()

                for other_col in range(9):
                    if other_col != col:
                        neighbor = (row, other_col)
                        self.arcs.add((var, neighbor))
                        self.neighbors[var].add(neighbor)

                for other_row in range(9):
                    if other_row != row:
                        neighbor = (other_row, col)
                        self.arcs.add((var, neighbor))
                        self.neighbors[var].add(neighbor)

                box_row, box_col = row // 3, col // 3
                for i in range(3):
                    for j in range(3):
                        neighbor = (box_row * 3 + i, box_col * 3 + j)
                        if neighbor != var:
                            self.arcs.add((var, neighbor))
                            self.neighbors[var].add(neighbor)

    def _initialize_domains(self):

        for row in range(9):
            for col in range(9):
                if self.puzzle.grid[row, col] != 0:
                    self.domains[(row, col)] = {self.puzzle.grid[row, col]}
                else:
                    self.domains[(row, col)] = set(range(1, 10))

        # forward checking
        for var in self.domains:
            if len(self.domains[var]) == 1:
                self._forward_check(var, next(iter(self.domains[var])), set())

    def solve(self) -> bool:
        # backtracnking, forward chekcing and ac-3
        if not self.ac3():
            return False

        assignment = {}
        for var in self.domains:
            if len(self.domains[var]) == 1:
                assignment[var] = next(iter(self.domains[var]))

        return self._backtrack(assignment)

    def ac3(self) -> bool:

        queue = deque(self.arcs)

        while queue:
            xi, xj = queue.popleft()

            if self._revise(xi, xj):
                if len(self.domains[xi]) == 0:
                    return False

                for xk in self._get_neighbors(xi):
                    if xk != xj:
                        queue.append((xk, xi))

        return True

    def _revise(self, xi, xj):
        # modifying domains for all cells
        revised = False

        for x in list(self.domains[xi]):
            conflict = True
            for y in self.domains[xj]:
                if x != y:
                    conflict = False
                    break

            if conflict:
                self.domains[xi].remove(x)
                revised = True

        return revised

    def _backtrack(self, assignment):
        # recursive
        if len(assignment) == 81:
            return True

        var = self._select_unassigned_variable(assignment)

        for value in self._order_domain_values(var, assignment):
            if self._is_consistent(var, value, assignment):
                assignment[var] = value
                old_domains = copy.deepcopy(self.domains)

                # Forward checking
                if self._forward_check(var, value, assignment):
                    if self._backtrack(assignment):
                        # Update puzzle with solution
                        for (row, col), val in assignment.items():
                            self.puzzle.grid[row, col] = val
                        return True

                # Backtrack
                del assignment[var]
                self.domains = old_domains

        return False

    def _is_consistent(self, var, value, assignment):

        row, col = var

        for other_col in range(9):
            if other_col != col and (row, other_col) in assignment:
                if assignment[(row, other_col)] == value:
                    return False

        for other_row in range(9):
            if other_row != row and (other_row, col) in assignment:
                if assignment[(other_row, col)] == value:
                    return False

        box_row, box_col = row // 3, col // 3
        for i in range(3):
            for j in range(3):
                other_row = box_row * 3 + i
                other_col = box_col * 3 + j
                if (other_row, other_col) != (row, col) and (
                    other_row,
                    other_col,
                ) in assignment:
                    if assignment[(other_row, other_col)] == value:
                        return False

        return True

    def _select_unassigned_variable(self, assignment):
        # via mrv
        unassigned = [var for var in self.domains if var not in assignment]
        return min(unassigned, key=lambda var: len(self.domains[var]))

    def _order_domain_values(self, var, assignment):
        # lcv
        values = list(self.domains[var])
        return sorted(
            values, key=lambda val: self._count_conflicts(var, val, assignment)
        )

    def _count_conflicts(self, var, val, assignment):

        row, col = var
        conflicts = 0

        for other_col in range(9):
            if other_col != col and (row, other_col) not in assignment:
                if val in self.domains[(row, other_col)]:
                    conflicts += 1

        for other_row in range(9):
            if other_row != row and (other_row, col) not in assignment:
                if val in self.domains[(other_row, col)]:
                    conflicts += 1

        box_row, box_col = row // 3, col // 3
        for i in range(3):
            for j in range(3):
                other_row = box_row * 3 + i
                other_col = box_col * 3 + j
                if (other_row, other_col) != (row, col) and (
                    other_row,
                    other_col,
                ) not in assignment:
                    if val in self.domains[(other_row, other_col)]:
                        conflicts += 1

        return conflicts

    def _forward_check(self, var, value, assignment):

        for neighbor in self.neighbors[var]:
            if neighbor not in assignment and value in self.domains[neighbor]:
                self.domains[neighbor].remove(value)
                if len(self.domains[neighbor]) == 0:
                    return False
        return True

    def _get_neighbors(self, var):

        return self.neighbors[var]


class SudokuSolverGA:
    # incase csp isnt working

    def __init__(
        self,
        puzzle: Sudoku,
        population_size: int = 100,
        max_generations: int = 1000,
        mutation_rate: float = 0.2,
        elite_size: int = 5,
        tournament_size: int = 5,
    ):
        self.puzzle = puzzle
        self.population_size = population_size
        self.max_generations = max_generations
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
        self.tournament_size = tournament_size
        self.fitness_cache = {}
        self.best_fitness_history = []
        self.avg_fitness_history = []

        # Adaptive parameters
        self.adaptive_mutation = True
        self.diversity_threshold = 0.1

        # Initialize population
        self.population = self._initialize_population()

    def _initialize_population(self):

        population = []
        for _ in range(self.population_size):
            # Create individual by filling empty cells with random valid values
            individual = self.puzzle.copy()
            empty_cells = individual.get_empty_cells()

            for row, col in empty_cells:
                possible = individual.get_possible_values(row, col)
                if possible:
                    individual.grid[row, col] = random.choice(list(possible))

            population.append(individual)
        return population

    def calculate_fitness(self, individual: Sudoku) -> float:
        # with memoization
        grid_tuple = tuple(map(tuple, individual.grid))
        if grid_tuple in self.fitness_cache:
            return self.fitness_cache[grid_tuple]

        # Count violations using numpy for speed
        violations = 0

        for row in range(9):
            values = individual.grid[row, :]
            violations += len(values) - len(np.unique(values))

        for col in range(9):
            values = individual.grid[:, col]
            violations += len(values) - len(np.unique(values))

        for block_row in range(0, 9, 3):
            for block_col in range(0, 9, 3):
                block = individual.grid[
                    block_row : block_row + 3, block_col : block_col + 3
                ]
                violations += len(block.flatten()) - len(np.unique(block))

        # Fitness inversely proportional to violations
        fitness = 1.0 / (1.0 + violations)
        self.fitness_cache[grid_tuple] = fitness
        return fitness

    def evolve(self, verbose: bool = True) -> Sudoku:
        # optimize
        best_fitness = 0
        no_improvement = 0
        max_no_improvement = 50

        for generation in tqdm(range(self.max_generations), disable=not verbose):

            fitnesses = [self.calculate_fitness(ind) for ind in self.population]
            best_idx = np.argmax(fitnesses)
            current_best = fitnesses[best_idx]

            self.best_fitness_history.append(current_best)
            self.avg_fitness_history.append(np.mean(fitnesses))

            if current_best == 1.0:
                if verbose:
                    print(f"\nSolution found in generation {generation + 1}!")
                return self.population[best_idx]

            if self.adaptive_mutation:
                diversity = np.std(fitnesses)
                if diversity < self.diversity_threshold:
                    self.mutation_rate = min(0.5, self.mutation_rate * 1.2)
                else:
                    self.mutation_rate = max(0.05, self.mutation_rate * 0.9)

            # Check for stagnation
            if current_best > best_fitness:
                best_fitness = current_best
                no_improvement = 0
            else:
                no_improvement += 1
                if no_improvement >= max_no_improvement:
                    if verbose:
                        print("\nStopping early due to lack of improvement")
                    break

            # Create new population
            new_population = []

            # Elitism
            elite_indices = np.argsort(fitnesses)[-self.elite_size :]
            for idx in elite_indices:
                new_population.append(self.population[idx].copy())

            # Fill rest of population
            while len(new_population) < self.population_size:
                # Selection
                parent1 = self._tournament_selection(fitnesses)
                parent2 = self._tournament_selection(fitnesses)

                # Crossover
                child = self._smart_crossover(parent1, parent2)

                # Mutation
                self._targeted_mutation(child)

                new_population.append(child)

            self.population = new_population

        # Return best individual
        fitnesses = [self.calculate_fitness(ind) for ind in self.population]
        best_idx = np.argmax(fitnesses)
        return self.population[best_idx]

    def _smart_crossover(self, parent1: Sudoku, parent2: Sudoku) -> Sudoku:
        # preserving good blocks
        child = self.puzzle.copy()

        parent1_blocks = self._evaluate_blocks(parent1)
        parent2_blocks = self._evaluate_blocks(parent2)

        # Select best blocks from either parent
        for block_row in range(3):
            for block_col in range(3):
                block_idx = block_row * 3 + block_col
                if parent1_blocks[block_idx] >= parent2_blocks[block_idx]:
                    source = parent1
                else:
                    source = parent2

                for i in range(3):
                    for j in range(3):
                        row = block_row * 3 + i
                        col = block_col * 3 + j
                        if (row, col) not in child.fixed_cells:
                            child.grid[row, col] = source.grid[row, col]

        return child

    def _evaluate_blocks(self, sudoku: Sudoku) -> List[float]:
        # 3x3
        block_fitness = []

        for block_row in range(3):
            for block_col in range(3):
                violations = 0
                values = []

                for i in range(3):
                    for j in range(3):
                        row = block_row * 3 + i
                        col = block_col * 3 + j
                        values.append(sudoku.grid[row, col])

                violations += len(values) - len(set(values))

                for i in range(3):
                    row = block_row * 3 + i
                    row_values = sudoku.grid[row, :]
                    violations += len(row_values) - len(np.unique(row_values))

                    col = block_col * 3 + i
                    col_values = sudoku.grid[:, col]
                    violations += len(col_values) - len(np.unique(col_values))

                block_fitness.append(1.0 / (1.0 + violations))

        return block_fitness

    def _targeted_mutation(self, sudoku: Sudoku):
        # fpr problematic areas
        if random.random() > self.mutation_rate:
            return

        # Most violated block
        block_fitness = self._evaluate_blocks(sudoku)
        worst_block = np.argmin(block_fitness)
        block_row, block_col = divmod(worst_block, 3)

        mutable = []
        for i in range(3):
            for j in range(3):
                row = block_row * 3 + i
                col = block_col * 3 + j
                if (row, col) not in sudoku.fixed_cells:
                    mutable.append((row, col))

        if len(mutable) >= 2:
            # Swap two cells causing conflicts
            cell1, cell2 = random.sample(mutable, 2)
            sudoku.grid[cell1], sudoku.grid[cell2] = (
                sudoku.grid[cell2],
                sudoku.grid[cell1],
            )


class SudokuClassifier:
    # ml to predict dofficulty

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_split=5, random_state=42
        )
        self.model_trained = False
        self.load_or_train_model()

    def load_or_train_model(self):

        model_path = "sudoku_classifier_kaggle.pkl"
        features_path = "sudoku_features.npy"
        labels_path = "sudoku_labels.npy"

        if os.path.exists(model_path):
            try:
                with open(model_path, "rb") as f:
                    self.model = pickle.load(f)
                self.model_trained = True
                print("Loaded pre-trained classifier model")
                return
            except Exception as e:
                print(f"Error loading model: {e}. Will train new model.")

        # Train new model
        print("Training Sudoku classifier...")
        start_time = time.time()

        # Load dataset
        X, y = self.load_kaggle_dataset()
        if X is None or y is None:
            print("Failed to load dataset. Using fallback method.")
            return

        # Check for cached features
        if os.path.exists(features_path) and os.path.exists(labels_path):
            try:
                X_features = np.load(features_path)
                y = np.load(labels_path)
                print("Loaded cached features")
            except:
                print("Extracting features...")
                X_features = np.array(
                    [self._extract_features(grid) for grid in tqdm(X)]
                )
                np.save(features_path, X_features)
                np.save(labels_path, y)
        else:
            print("Extracting features...")
            X_features = np.array([self._extract_features(grid) for grid in tqdm(X)])
            np.save(features_path, X_features)
            np.save(labels_path, y)

        # Train model
        print("Training model...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_features, y, test_size=0.2, random_state=42
        )

        self.model.fit(X_train, y_train)
        self.model_trained = True

        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model trained with accuracy: {accuracy:.2f}")
        print(f"Training time: {time.time()-start_time:.2f} seconds")

        # Save model
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {model_path}")

    def load_kaggle_dataset(self, sample_size=5000):

        try:

            df = pd.read_csv("data/sudoku.csv")

            # Sample the dataset if it's too large
            if len(df) > sample_size:
                df = df.sample(sample_size, random_state=42)

            # Extract puzzles and solutions
            quizzes = df["quizzes"].values
            solutions = df["solutions"].values

            # Convert to numpy arrays
            X = np.array([self._puzzle_to_grid(puzzle) for puzzle in quizzes])
            y = np.array(
                [self._calculate_difficulty(solution) for solution in solutions]
            )

            return X, y

        except Exception as e:
            print(f"Error loading Kaggle dataset: {e}")
            return None, None

    def _puzzle_to_grid(self, puzzle_str):

        grid = np.zeros((9, 9), dtype=int)
        for i in range(9):
            for j in range(9):
                grid[i, j] = int(puzzle_str[i * 9 + j])
        return grid

    def _calculate_difficulty(self, solution_str):

        # Number of empty cells as proxy for difficulty
        empty_cells = solution_str.count("0")

        if empty_cells < 30:
            return 0  # Easy
        elif empty_cells < 45:
            return 1  # Medium
        elif empty_cells < 60:
            return 2  # Hard
        else:
            return 3  # Expert

    def train_model(self):

        print("Training Sudoku classifier with Kaggle dataset...")

        X, y = self.load_kaggle_dataset()
        if X is None or y is None:
            print("Failed to load dataset. Using fallback method.")
            return

        print("Extracting features from puzzles...")
        X_features = np.array([self._extract_features(grid) for grid in tqdm(X)])

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_features, y, test_size=0.2, random_state=42
        )

        # Train model
        print("Training Random Forest classifier...")
        self.model.fit(X_train, y_train)
        self.model_trained = True

        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model trained with accuracy: {accuracy:.2f}")

        # Save model
        with open("sudoku_classifier_kaggle.pkl", "wb") as f:
            pickle.dump(self.model, f)
        print("Model saved to sudoku_classifier_kaggle.pkl")

    def _extract_features(self, grid):
        # optimizing without full use of csp
        puzzle = Sudoku(grid)
        features = []

        # 1. Basic puzzle features
        clue_count = np.sum(puzzle.grid != 0)
        empty_cells = 81 - clue_count
        features.extend([clue_count, empty_cells])

        # 2. Possible values statistics
        possible_values_counts = []
        for row in range(9):
            for col in range(9):
                if puzzle.grid[row, col] == 0:
                    possible = puzzle.get_possible_values(row, col)
                    possible_values_counts.append(len(possible))

        if possible_values_counts:
            features.append(np.mean(possible_values_counts))
            features.append(np.min(possible_values_counts))
            features.append(np.max(possible_values_counts))
            features.append(np.std(possible_values_counts))
        else:
            features.extend([0, 0, 0, 0])

        # 3. Row/column/block statistics
        row_counts = []
        col_counts = []
        block_counts = []

        for i in range(9):
            row_counts.append(np.sum(puzzle.grid[i] != 0))
            col_counts.append(np.sum(puzzle.grid[:, i] != 0))

            block_row = (i // 3) * 3
            block_col = (i % 3) * 3
            block = puzzle.grid[block_row : block_row + 3, block_col : block_col + 3]
            block_counts.append(np.sum(block != 0))

        features.append(np.mean(row_counts))
        features.append(np.std(row_counts))
        features.append(np.mean(col_counts))
        features.append(np.std(col_counts))
        features.append(np.mean(block_counts))
        features.append(np.std(block_counts))

        # 4. Solving metrics
        singles = 0
        for row in range(9):
            for col in range(9):
                if (
                    puzzle.grid[row, col] == 0
                    and len(puzzle.get_possible_values(row, col)) == 1
                ):
                    singles += 1
        features.append(singles)

        # Count cells with 2 possible values
        doubles = 0
        for row in range(9):
            for col in range(9):
                if (
                    puzzle.grid[row, col] == 0
                    and len(puzzle.get_possible_values(row, col)) == 2
                ):
                    doubles += 1
        features.append(doubles)

        return np.array(features)

    def classify_puzzle(self, puzzle: Sudoku) -> Tuple[str, bool]:
        # classify and check validity

        if not puzzle.is_valid():
            return "invalid", False

        features = self._extract_features(puzzle.grid).reshape(1, -1)
        difficulty_code = self.model.predict(features)[0]

        difficulties = {
            0: "easy (30-44 empty cells)",
            1: "medium (45-59 empty cells)",
            2: "hard (60-74 empty cells)",
            3: "expert (75+ empty cells)",
        }
        return difficulties.get(difficulty_code, "unknown"), True


class SudokuVisualizer:
    # cli interface

    @staticmethod
    def visualize_grid(
        sudoku: Sudoku,
        title: str = "Sudoku Grid",
        show_notes=False,
        highlight_incorrect=False,
    ):

        fig, ax = plt.subplots(figsize=(10, 10))

        # colormap for the grid
        cmap = plt.get_cmap("YlGnBu")
        norm = plt.Normalize(0, 9)

        for i in range(10):
            line_width = 2 if i % 3 == 0 else 0.5
            ax.axhline(i, color="black", linewidth=line_width)
            ax.axvline(i, color="black", linewidth=line_width)

        # Get incorrect cells if needed
        incorrect_cells = set()
        if highlight_incorrect:
            incorrect_cells = sudoku.get_incorrect_cells()

        # Fill cells
        for i in range(9):
            for j in range(9):
                value = sudoku.grid[i, j]

                # Highlight incorrect cells
                if (i, j) in incorrect_cells:
                    ax.add_patch(
                        plt.Rectangle((j, 8 - i), 1, 1, color="lightcoral", alpha=0.5)
                    )

                # Color user entries differently
                elif (i, j) in sudoku.user_entries:
                    ax.add_patch(
                        plt.Rectangle((j, 8 - i), 1, 1, color="lightgreen", alpha=0.3)
                    )

                # Mark fixed cells
                elif (i, j) in sudoku.fixed_cells:
                    ax.add_patch(
                        plt.Rectangle((j, 8 - i), 1, 1, color="lightgray", alpha=0.3)
                    )

                if value != 0:
                    # Add value
                    ax.text(
                        j + 0.5,
                        8 - i + 0.5,
                        str(value),
                        ha="center",
                        va="center",
                        fontsize=16,
                        fontweight="bold" if (i, j) in sudoku.fixed_cells else "normal",
                    )
                elif show_notes and (i, j) in sudoku.notes:
                    # Show notes for empty cells
                    notes = sudoku.notes[(i, j)]
                    note_size = 0.2
                    for num in range(1, 10):
                        row_offset = (num - 1) // 3 * note_size
                        col_offset = (num - 1) % 3 * note_size
                        if num in notes:
                            ax.text(
                                j + 0.2 + col_offset,
                                8 - i + 0.8 - row_offset,
                                str(num),
                                ha="center",
                                va="center",
                                fontsize=8,
                                color="blue",
                            )

        ax.set_xlim(0, 9)
        ax.set_ylim(0, 9)
        ax.set_title(title, fontsize=16)
        ax.axis("off")

        plt.tight_layout()
        plt.show()


def get_user_puzzle():
    # user's puzzle
    print("\nEnter your Sudoku puzzle (use 0 for empty cells):")
    print("Enter each row as 9 numbers separated by spaces")

    puzzle = []
    for i in range(9):
        while True:
            row_input = input(f"Row {i+1}: ").strip()
            numbers = row_input.split()

            if len(numbers) != 9:
                print("Please enter exactly 9 numbers per row")
                continue

            try:
                row = [int(num) for num in numbers]
                if any(num < 0 or num > 9 for num in row):
                    print("Numbers must be between 0 and 9")
                    continue

                puzzle.append(row)
                break
            except ValueError:
                print("Please enter numbers only")

    return puzzle


def analyze_user_puzzle():
    # classify it, check if its valid, if yes, give solution
    print("\n=== Sudoku Puzzle Analyzer ===")

    puzzle_grid = get_user_puzzle()
    puzzle = Sudoku(puzzle_grid)

    print("\nYour puzzle:")
    puzzle.print_grid()
    SudokuVisualizer.visualize_grid(puzzle, "Your Puzzle")

    classifier = SudokuClassifier()
    difficulty, valid = classifier.classify_puzzle(puzzle)

    if not valid:
        print("\nThis puzzle is invalid (contains conflicts)!")
        incorrect = puzzle.get_incorrect_cells()
        print(f"Found {len(incorrect)} incorrect cells.")
        SudokuVisualizer.visualize_grid(
            puzzle, "Invalid Puzzle", highlight_incorrect=True
        )
        return

    print(f"\nPuzzle classification: {difficulty} difficulty")

    print("\nSolving puzzle...")

    # CSP first
    csp = SudokuCSP(puzzle)
    start_time = time.time()
    solved = csp.solve()
    csp_time = time.time() - start_time

    if solved:
        print(f"\nSolved using CSP in {csp_time:.2f} seconds:")
        csp.puzzle.print_grid()
        SudokuVisualizer.visualize_grid(csp.puzzle, "Solved Puzzle")
        return

    # CSP fails, GA
    print("\nCSP couldn't solve, trying Genetic Algorithm...")
    solver = SudokuSolverGA(
        puzzle,
        population_size=200,
        max_generations=500,
        mutation_rate=0.3,
        elite_size=10,
        tournament_size=5,
    )

    start_time = time.time()
    solution = solver.solve_puzzle(verbose=True)
    ga_time = time.time() - start_time

    if solution.is_solved():
        print(f"\nSolved using GA in {ga_time:.2f} seconds:")
        solution.print_grid()
        SudokuVisualizer.visualize_grid(solution, "Solved Puzzle")
    else:
        print("\nCould not solve this puzzle completely.")
        print("Best solution found:")
        solution.print_grid()
        SudokuVisualizer.visualize_grid(solution, "Best Solution Found")


# comparing ga and csp
def compare_solvers(num_puzzles=5, difficulty="medium"):

    puzzles = []
    csp_times = []
    ga_times = []
    csp_success = []
    ga_success = []

    generator = SudokuGeneratorGA(difficulty)
    print(f"Generating {num_puzzles} {difficulty} puzzles...")
    for _ in tqdm(range(num_puzzles)):
        puzzle = generator.generate_puzzle()
        puzzles.append(puzzle)

    # Test each solver on all puzzles
    print("\nTesting CSP solver...")
    for puzzle in tqdm(puzzles):
        csp = SudokuCSP(puzzle.copy())
        start_time = time.time()
        solved = csp.solve()
        csp_time = time.time() - start_time

        csp_times.append(csp_time)
        csp_success.append(1 if solved else 0)

    print("\nTesting GA solver...")
    for puzzle in tqdm(puzzles):
        solver = SudokuSolverGA(
            puzzle.copy(),
            population_size=100,  # Reduced for faster testing
            max_generations=200,  # Reduced for faster testing
            mutation_rate=0.2,
        )
        start_time = time.time()
        solution = solver.evolve(verbose=False)
        ga_time = time.time() - start_time

        ga_times.append(ga_time)
        ga_success.append(1 if solution.is_solved() else 0)

    # Calculate metrics
    csp_success_rate = sum(csp_success) / num_puzzles * 100
    ga_success_rate = sum(ga_success) / num_puzzles * 100
    avg_csp_time = np.mean(csp_times)
    avg_ga_time = np.mean(ga_times)

    # Create plots
    plt.figure(figsize=(15, 5))

    # Plot 1: Success Rate Comparison
    plt.subplot(1, 2, 1)
    plt.bar(["CSP", "GA"], [csp_success_rate, ga_success_rate], color=["blue", "green"])
    plt.title("Success Rate Comparison")
    plt.ylabel("Success Rate (%)")
    plt.ylim(0, 100)

    # Plot 2: Solving Time Comparison
    plt.subplot(1, 2, 2)
    plt.bar(["CSP", "GA"], [avg_csp_time, avg_ga_time], color=["blue", "green"])
    plt.title("Average Solving Time Comparison")
    plt.ylabel("Time (seconds)")

    plt.suptitle(f"Solver Comparison on {difficulty} Puzzles (n={num_puzzles})")
    plt.tight_layout()
    plt.show()

    # Print summary
    print("\n=== Solver Comparison Results ===")
    print(f"CSP Success Rate: {csp_success_rate:.1f}%")
    print(f"GA Success Rate: {ga_success_rate:.1f}%")
    print(f"Average CSP Time: {avg_csp_time:.2f} seconds")
    print(f"Average GA Time: {avg_ga_time:.2f} seconds")


def play_sudoku():
    # main func
    print("--- Sudoku Game ---")
    print("Difficulty:")
    print("1. Easy")
    print("2. Medium")
    print("3. Hard")
    print("4. Expert")

    difficulty_choice = input("Enter choice (1-4): ").strip()
    difficulties = {"1": "easy", "2": "medium", "3": "hard", "4": "expert"}
    difficulty = difficulties.get(difficulty_choice, "medium")

    # Generate puzzle
    generator = SudokuGeneratorGA(difficulty)
    puzzle = generator.generate_puzzle()

    # Initialize game
    game = puzzle.copy()
    game.generate_notes()

    while True:
        print("\nCurrent puzzle:")
        game.print_grid()

        print("\nOptions:")
        print("1. Make a move")
        print("2. Get hint")
        print("3. Highlight incorrect cells")
        print("4. Show/hide notes")
        print("5. Undo last move")
        print("6. Restart game")
        print("7. Check solution")
        print("8. Exit")

        choice = input("Enter your choice (1-8): ").strip()

        if choice == "1":  # Make a move
            try:
                row = int(input("Enter row (1-9): ")) - 1
                col = int(input("Enter column (1-9): ")) - 1
                value = int(input("Enter value (1-9): "))

                if not (0 <= row < 9 and 0 <= col < 9 and 1 <= value <= 9):
                    print("Invalid input! Please enter numbers within range.")
                    continue

                if game.make_move(row, col, value):
                    print("Move made successfully!")
                    game.generate_notes()  # Update notes after move
                else:
                    print("Cannot modify fixed cell!")
            except ValueError:
                print("Invalid input! Please enter numbers only.")

        elif choice == "2":  # Get hint
            row, col, value = game.get_hint()
            if row == -1:
                print("No hints available - puzzle is complete!")
            else:
                print(f"Hint: Put {value} at row {row+1}, column {col+1}")
                use_hint = input("Use this hint? (y/n): ").lower().strip()
                if use_hint == "y":
                    game.make_move(row, col, value)
                    game.generate_notes()

        elif choice == "3":  # Highlight incorrect cells
            SudokuVisualizer.visualize_grid(
                game,
                "Sudoku with Incorrect Cells Highlighted",
                highlight_incorrect=True,
            )

        elif choice == "4":  # Toggle notes
            show_notes = not ("notes" in locals() and show_notes)
            SudokuVisualizer.visualize_grid(
                game, "Sudoku with Notes", show_notes=show_notes
            )

        elif choice == "5":  # Undo last move
            if game.undo_move():
                print("Undo successful!")
                game.generate_notes()
            else:
                print("Nothing to undo!")

        elif choice == "6":  # Restart game
            game.restart_game()
            print("Game restarted!")

        elif choice == "7":  # Check solution
            if game.is_solved():
                print("Congratulations! You solved the puzzle correctly!")
                SudokuVisualizer.visualize_grid(game, "Solved Puzzle")
                break
            else:
                print("Puzzle is not yet solved or has errors.")
                incorrect = game.get_incorrect_cells()
                if incorrect:
                    print(f"Found {len(incorrect)} incorrect cells.")

        elif choice == "8":  # Exit
            print("Thanks for playing!")
            break

        else:
            print("Invalid choice! Please enter a number between 1-8.")


def main_menu():

    while True:
        print("\nMain Menu:")
        print("1. Play Sudoku")
        print("2. Analyze and solve your puzzle")
        print("3. Compare CSP vs GA solvers")
        print("4. Exit")

        choice = input("Enter your choice (1-4): ").strip()

        if choice == "1":
            play_sudoku()
        elif choice == "2":
            analyze_user_puzzle()
        elif choice == "3":
            difficulty = (
                input("Enter difficulty (easy/medium/hard/expert): ").strip().lower()
            )
            num_puzzles = int(input("Enter number of puzzles to test (1-20): "))
            compare_solvers(num_puzzles, difficulty)
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice, please try again")


if __name__ == "__main__":
    main_menu()
