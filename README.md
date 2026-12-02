[![make.fun — nonogram-solver-01-run-20261202](https://img.shields.io/badge/make.fun-nonogram--solver--01--run--20261202-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![deterministic — Node 22](https://img.shields.io/badge/deterministic-Node%2022-green)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward — $150 top 50](https://img.shields.io/badge/reward-%24150%20top%2050-orange)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

A deterministic nonogram (paint-by-numbers) solver for the
[make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202):
one program answers a whole set of 10 puzzles in a single run, inside one
60-second wall budget, with byte-identical output on every run.

## How it works

- **Line solver:** forward/backward feasibility dynamic programming, O(n·k)
  per line, no placement enumeration. A line is re-solved only when one of
  its cells changes (dirty-line queue).
- **Search:** depth-first search with an explicit stack and trail-based
  undo (the grid is never copied). At each node, candidate cells are probed
  both ways; a value whose opposite contradicts, or cells fixed the same way
  under both values, are forced. A trial that completes the grid is kept as
  the solution. Probe candidates come from the lines that forced cells since
  the last probe, so probing stays near what just changed.
- **Budget:** counted in line-DP work units, never the wall clock (the
  program never reads the clock). Work is split across the set smallest
  puzzle first, then round-robin with doubling slices capped at the
  remaining total. A puzzle that runs out of budget still gets a well-formed
  grid, so every instance is answered in format.

## Run

Node 22, standard library only. `main.ts` at the repository root.

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one line per row,
`#` filled, `.` empty.

## Practice set

On the kit's practice set the solver answers 5 of 10 puzzles (score
500,000); the four 60–70 puzzles and one 40–50 puzzle need search beyond
the current budget. Work continues on a stronger search.
