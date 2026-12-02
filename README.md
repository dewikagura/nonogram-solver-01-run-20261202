# nonogram-solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/dewikagura/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/dewikagura/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun bounty `nonogram-solver-01-run-20261202`,
written from scratch in TypeScript (Node 22, no dependencies, nothing
installed). One run answers all 10 instances of a set.

## How it works

- **Exact line solver** — a forward/backward dynamic program over block
  placements decides, for each row and column, every cell that is the same
  in all placements consistent with the known cells. Cost is O(blocks x
  length) per line; no placement is ever enumerated.
- **Propagation** — a queue drives line solving to a fixed point, marking
  only the crossing lines of cells that actually changed.
- **Probing** — when propagation stalls, every unknown cell is tried both
  ways on a copy; a value that contradicts fixes the cell to the other
  value.
- **Depth-first search** — branches on the unknown cell in the most
  constrained row (fewest unknowns, ties broken by column), filled first,
  with propagation at every node.

## Determinism

All budgets are counted in work (line solves, probes, search nodes), never
in wall-clock time. There are no clock reads, no randomness and no network
access; the only environment reads are the two sanctioned input/output
directory variables, so two runs write byte-identical outputs.

## Local test

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
