# nonogram-solver

[![make.fun nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/eightman999/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/eightman999/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

An entry for [make.fun's nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).

`main.ts` is a nonogram solver in TypeScript (Node 22): forward/backward line-automaton DP for per-cell possibility masks, queue-driven row/column propagation, and depth-first search branching on the most constrained line; practice score 400,000 of 1,000,000 (house line-guess baseline cannot finish any practice puzzle).
