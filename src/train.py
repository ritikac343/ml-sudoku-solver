import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

X = np.load("data/X.npy")
y = np.load("data/y.npy")

# flatten each sudoku to make vectors
X = X.reshape(-1, 81)
y = y.reshape(-1, 81)

# divide each digit by 9 to make numbers smaller for neural network
X = X/9.0

# 0-index
y = y - 1

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)


# create neural network 
class SudokuNet(nn.Module):
    
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(81, 512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(256, 81 * 9)
        )

    def forward(self, x):
        x = self.net(x)
        return x.reshape(-1, 81, 9)

# put puzzles & solutions into one dataset
dataset = TensorDataset(X, y)

# split into 80% training & 20% validation 
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataest = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# process multiple puzzles at once
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataest,
    batch_size=64,
    shuffle=False,
)

# create neural network
model = SudokuNet()

# measure accuracy of digit predictions
criterion = nn.CrossEntropyLoss()

# update network's weights
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)

# create training loop
num_epochs = 10

for epoch in range(num_epochs):
    model.train()

    total_train_loss = 0.0
    train_correct = 0
    train_cells = 0

    for puzzles, solutions in train_loader:
        optimizer.zero_grad()

        outputs = model(puzzles)

        blank_mask = puzzles == 0
        
        outputs_flat = outputs.reshape(-1, 9)
        solutions_flat = solutions.reshape(-1)
        blank_mask_flat = blank_mask.reshape(-1)

        loss = criterion(
            outputs_flat[blank_mask_flat],
            solutions_flat[blank_mask_flat],
        )

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

        predicted_digits = outputs.argmax(dim=2)

        train_correct += (
            predicted_digits[blank_mask] == solutions[blank_mask]
        ).sum().item()

        train_cells += blank_mask.sum().item()
    
    train_loss = total_train_loss / len(train_loader)
    train_accuracy = train_correct / train_cells
    
    # check performance on validation data
    model.eval()

    total_val_loss = 0.0
    val_correct = 0
    val_cells  = 0

    with torch.no_grad():
        for puzzles, solutions in val_loader:
            outputs = model(puzzles)

            loss = criterion(
                outputs.reshape(-1, 9),
                solutions.reshape(-1),
            )

            total_val_loss += loss.item()

            predicted_digits = outputs.argmax(dim=2)

            val_correct += (
                predicted_digits == solutions
            ).sum().item()

            val_cells += solutions.numel()

    val_loss = total_val_loss / len(val_loader)
    val_accuracy = val_correct / val_cells

    print(
        f"Epoch {epoch + 1}/{num_epochs} |"
        f"Train loss: {train_loss:.4f}|"
        f"Train accuracy: {train_accuracy:.2%}|"
        f"Validation loss: {val_loss:.4f}|"
        f"Validation accuracy: {val_accuracy:.2%}|"
        
    )

torch.save(model.state_dict(), "models/sudoku_model.pth")
print("Saved model to models/sudoku_model.pth")