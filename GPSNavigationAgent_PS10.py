"""
Artificial and Computational Intelligence (AIMLCZG557) - Assignment 1
PS10 - GPS Navigation Agent (A* search)

Problem summary
---------------
The city map is a grid. The "Transition matrix" says which cells the agent
may drive through (1 = open road, 0 = blockade: water body or flooded area).
The "Cost matrix" gives the points the agent collects when it is on a cell
(for example +5 near a safe place, -3 on a flooded road).

Goal: reach home through the FEWEST squares and, among all such routes,
collect the MAXIMUM points. Moves are up, down, left and right only.

How the cost is modelled (assumption, stated clearly)
-----------------------------------------------------
Every route is scored by a pair (squares_moved, -points):
    1. fewer squares moved is always better (the "shortest path"),
    2. if two routes are equally short, the one with more points is better.
Python compares tuples element by element, so this "lexicographic" cost
plugs straight into A*. The printed "Path cost" is the total points of every
cell on the path, start and goal included. With the sample grid this gives
exactly the sample path, with 42 points.

Heuristic (admissible and consistent)
-------------------------------------
h(n) = (d, -max_point * d), where d is the Manhattan distance to the goal and
max_point is the largest value in the cost matrix. At least d more squares
are needed (no diagonal moves) and those squares can earn at most
max_point each, so h never overestimates the true remaining cost.

Usage
-----
    python GPSNavigationAgent_PS10.py [input_file] [output_file]
Defaults: inputPS10.txt and outputPS10.txt in the current folder.

Optional input lines "Start: (r, c)" and "Goal: (r, c)" set the positions.
Without them the start is the top-left cell and the goal is the
bottom-right cell.
"""

import heapq
import os
import re
import sys
import time

DEFAULT_INPUT_FILE = "inputPS10.txt"
DEFAULT_OUTPUT_FILE = "outputPS10.txt"

# Up, down, left, right. No diagonal moves are allowed.
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class InputError(Exception):
    """Raised when the input file is missing, malformed or inconsistent."""


# --------------------------------------------------------------------------
# 1. Reading and validating the input file
# --------------------------------------------------------------------------

def read_input_file(file_name):
    """Read the input file and return its lines. Raise InputError on failure."""
    if not os.path.isfile(file_name):
        raise InputError("Input file '%s' was not found." % file_name)
    try:
        with open(file_name, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except (OSError, UnicodeDecodeError) as err:
        raise InputError("Could not read input file '%s': %s" % (file_name, err))
    if not any(line.strip() for line in lines):
        raise InputError("Input file '%s' is empty." % file_name)
    return lines


def parse_row(line, line_number):
    """Turn a text row such as '[1, 0, 1]' into a list of integers."""
    cleaned = line.strip().strip("[]").replace(",", " ")
    tokens = cleaned.split()
    if not tokens:
        raise InputError("Line %d: empty matrix row." % line_number)
    row = []
    for token in tokens:
        try:
            row.append(int(token))
        except ValueError:
            raise InputError("Line %d: '%s' is not a whole number." % (line_number, token))
    return row


def parse_position(line, line_number):
    """Read a position like 'Start: (0, 0)' and return (row, col)."""
    numbers = re.findall(r"-?\d+", line)
    if len(numbers) != 2:
        raise InputError("Line %d: a position needs exactly two numbers, e.g. (0, 0)." % line_number)
    return int(numbers[0]), int(numbers[1])


def parse_input(lines):
    """
    Split the file into the transition matrix, the cost matrix and the
    optional start and goal positions.
    """
    sections = {"transition": [], "cost": []}
    start = goal = None
    current = None

    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith("transition"):
            current = "transition"
        elif lower.startswith("cost"):
            current = "cost"
        elif lower.startswith("start"):
            start = parse_position(line, number)
        elif lower.startswith("goal") or lower.startswith("end"):
            goal = parse_position(line, number)
        elif current is None:
            raise InputError("Line %d: matrix row found before a 'Transition matrix:' "
                             "or 'Cost matrix:' heading." % number)
        else:
            sections[current].append(parse_row(line, number))

    if not sections["transition"]:
        raise InputError("No 'Transition matrix:' section with rows was found.")
    if not sections["cost"]:
        raise InputError("No 'Cost matrix:' section with rows was found.")
    return sections["transition"], sections["cost"], start, goal


def validate_grid(transition, cost):
    """Check that both matrices are rectangular, the same size and sensible."""
    rows, cols = len(transition), len(transition[0])
    for name, matrix in (("Transition", transition), ("Cost", cost)):
        if len(matrix) != rows:
            raise InputError("%s matrix has %d rows, expected %d." % (name, len(matrix), rows))
        for index, row in enumerate(matrix):
            if len(row) != cols:
                raise InputError("%s matrix row %d has %d values, expected %d."
                                 % (name, index, len(row), cols))
    for r in range(rows):
        for c in range(cols):
            if transition[r][c] not in (0, 1):
                raise InputError("Transition matrix value at (%d, %d) is %d; only 0 or 1 "
                                 "is allowed." % (r, c, transition[r][c]))
    return rows, cols


def validate_position(position, label, transition, rows, cols):
    """Check that a start or goal cell is inside the grid and not blocked."""
    r, c = position
    if not (0 <= r < rows and 0 <= c < cols):
        raise InputError("%s position %s is outside the %dx%d grid." % (label, position, rows, cols))
    if transition[r][c] == 0:
        raise InputError("%s position %s is a blocked cell (water or flood)." % (label, position))


# --------------------------------------------------------------------------
# 2. The A* search
# --------------------------------------------------------------------------

def manhattan(cell, goal):
    """Number of squares between two cells when only straight moves are allowed."""
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


def heuristic(cell, goal, max_point):
    """Optimistic estimate (squares still needed, -best points still possible)."""
    distance = manhattan(cell, goal)
    return (distance, -max_point * distance)


def get_neighbours(cell, transition, rows, cols):
    """Yield the open cells reachable in one move (no diagonals, no blockades)."""
    r, c = cell
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and transition[nr][nc] == 1:
            yield (nr, nc)


def add_cost(a, b):
    """Add two (squares, -points) pairs."""
    return (a[0] + b[0], a[1] + b[1])


def a_star(transition, cost, start, goal):
    """
    Run A* from start to goal.
    Returns (path, nodes_expanded). path is None if the goal cannot be reached.
    """
    rows, cols = len(transition), len(transition[0])
    max_point = max(max(row) for row in cost)

    # g = cost from the start so far, as (squares moved, -points collected).
    start_g = (0, -cost[start[0]][start[1]])
    best_g = {start: start_g}
    came_from = {start: None}
    closed = set()
    counter = 0  # tie-breaker so the heap never has to compare cells

    # Each heap entry: (f, counter, g, cell) with f = g + h.
    open_list = [(add_cost(start_g, heuristic(start, goal, max_point)), counter, start_g, start)]
    nodes_expanded = 0

    while open_list:
        f, _, g, cell = heapq.heappop(open_list)
        if cell in closed:
            continue  # an older, worse copy of a cell we already expanded
        if cell == goal:
            return rebuild_path(came_from, goal), nodes_expanded

        closed.add(cell)
        nodes_expanded += 1

        for nxt in get_neighbours(cell, transition, rows, cols):
            if nxt in closed:
                continue
            step = (1, -cost[nxt[0]][nxt[1]])
            new_g = add_cost(g, step)
            if nxt not in best_g or new_g < best_g[nxt]:
                best_g[nxt] = new_g
                came_from[nxt] = cell
                counter += 1
                new_f = add_cost(new_g, heuristic(nxt, goal, max_point))
                heapq.heappush(open_list, (new_f, counter, new_g, nxt))

    return None, nodes_expanded  # open list ran out: goal is disconnected


def rebuild_path(came_from, goal):
    """Follow the parent links back from the goal to get the path in order."""
    path = []
    cell = goal
    while cell is not None:
        path.append(cell)
        cell = came_from[cell]
    path.reverse()
    return path


def path_points(path, cost):
    """Total points collected on every cell of the path, start and goal included."""
    return sum(cost[r][c] for r, c in path)


# --------------------------------------------------------------------------
# 3. Output
# --------------------------------------------------------------------------

def build_report(start, goal, path, cost, nodes_expanded, elapsed):
    """Build the result text in the format shown in the assignment."""
    lines = ["For a start position of %s and goal position of %s" % (start, goal)]
    if path is None:
        lines.append("No path found with A* algorithm: the goal cannot be reached "
                     "from the start.")
    else:
        lines.append("Path found with A* algorithm: %s" % path)
        lines.append("Path cost: %d" % path_points(path, cost))
    lines.append("Space complexity of A* algorithm: %d" % nodes_expanded)
    lines.append("Time complexity of A* algorithm: %s" % elapsed)
    return "\n".join(lines)


def write_output(file_name, text):
    """Write the result to the output file and print it on screen."""
    print(text)
    try:
        with open(file_name, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    except OSError as err:
        print("Could not write output file '%s': %s" % (file_name, err))


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT_FILE
    output_file = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_FILE

    try:
        transition, cost, start, goal = parse_input(read_input_file(input_file))
        rows, cols = validate_grid(transition, cost)
        start = start if start is not None else (0, 0)
        goal = goal if goal is not None else (rows - 1, cols - 1)
        validate_position(start, "Start", transition, rows, cols)
        validate_position(goal, "Goal", transition, rows, cols)
    except InputError as err:
        write_output(output_file, "Error: %s" % err)
        return 1

    # Time only the search itself ("time complexity" in the brief).
    begin = time.perf_counter()
    path, nodes_expanded = a_star(transition, cost, start, goal)
    elapsed = time.perf_counter() - begin

    write_output(output_file, build_report(start, goal, path, cost, nodes_expanded, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
