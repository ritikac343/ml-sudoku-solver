from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import random

class SudokuNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(81, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 81*9),
        )
    
    def forward(self, x):
        x = self.net(x)
        return x.reshape(-1, 81, 9)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

X = np.load(PROJECT_ROOT / "data" / "X.npy")
y = np.load(PROJECT_ROOT / "data" / "y.npy")

model = SudokuNet()
model.load_state_dict(
    torch.load(
        PROJECT_ROOT / "models" / "sudoku_model.pth",
        map_location="cpu"
    )
)

model.eval()

# choose a puzzle
p = random.randint(0, 9999)
puzzle = X[p]
correct_sol = y[p]

# prepare same way as training data
puzzle_tensor = torch.tensor(
    puzzle.reshape(1, 81) / 9.0,
    dtype = torch.float32,
)

with torch.no_grad():
    outputs = model(puzzle_tensor)
    predicted = outputs.argmax(dim=2).reshape(9,9).numpy() + 1

solved = puzzle.copy()
solved[puzzle == 0] = predicted[puzzle == 0]

print(f"Puzzle number {p}:")
print(puzzle)

print("\n Model prediction:")
print(solved)

print("\n Correct solution:")
print(correct_sol)

print("\n Correct cells:")
print(np.mean(solved == correct_sol))