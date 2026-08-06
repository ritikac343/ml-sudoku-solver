# ML Sudoku Solver

A neural network trained to predict the missing digits in Sudoku puzzles.

## How it works

1. Generate valid completed Sudoku boards.
2. Remove cells to create incomplete puzzles.
3. Train a PyTorch neural network to predict the digit in each cell.
4. Evaluate the model on puzzles that were not used during training.

The model treats each Sudoku cell as a classification problem with nine
possible classes, representing digits 1–9.

## Project structure

```text
data/       Generated training data
models/     Saved model weights
src/        Python source code