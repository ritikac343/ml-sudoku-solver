# ML Sudoku Solver

A machine learning project that trains a neural network to solve incomplete Sudoku puzzles.

The project generates thousands of Sudoku puzzles automatically, trains a PyTorch model to predict the missing digits, and evaluates its performance on unseen puzzles.

---

## Motivation

I built this project to learn the complete machine learning workflow from scratch, including:

- generating training data
- preprocessing datasets
- designing a neural network in PyTorch
- training and evaluating a model
- saving and loading trained models

Rather than using an existing dataset, I created my own pipeline to generate solved Sudoku boards and convert them into supervised learning examples.

---

## How it works

### 1. Generate training data

Random solved Sudoku boards are generated.

Numbers are then removed to create incomplete puzzles.

Example:

This generate puzzle:

5 3 . . 7 . . . .
6 . . 1 9 5 . . .
. 9 8 . . . . 6 .
...


Has the corresponding solution:

5 3 4 6 7 8 9 1 2
6 7 2 1 9 5 3 4 8
1 9 8 3 4 2 5 6 7
...

Each puzzle becomes one supervised learning example.

---

### 2. Prepare the data

Each Sudoku board is:

- flattened into a vector of 81 numbers
- normalised
- converted into PyTorch tensors

The target labels are converted into classes 0–8 so that each cell becomes a classification problem.

---

### 3. Neural network

Current architecture:

81 inputs
↓
Linear(81 → 256)
↓
ReLU
↓
Linear(256 → 256)
↓
ReLU
↓
Linear(256 → 729)

The final 729 outputs correspond to:

81 Sudoku cells × 9 possible digits

---

### 4. Training

The model is trained using:

- CrossEntropyLoss
- Adam Optimiser
- Mini-batch gradient descent

The dataset is split into training and validation sets to monitor generalisation.

---

## Project Structure

```
ml-sudoku-solver/
│
├── data/
│   ├── X.npy
│   └── y.npy
│
├── models/
│   └── sudoku_model.pth
│
├── src/
│   ├── generate_data.py
│   ├── train.py
│   └── solve.py
│
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ml-sudoku-solver.git
cd ml-sudoku-solver
```

Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

Generate training data

```bash
python src/generate_data.py
```

Train the model

```bash
python src/train.py
```

Solve a Sudoku

```bash
python src/solve.py
```

---

## Current Results

The model predicts the value of each Sudoku cell independently.

Current evaluation metrics include:

- Training loss
- Validation loss
- Cell prediction accuracy

---

## Limitations

This model does not explicitly enforce Sudoku rules, meaning it can occasionally predict invalid boards even when many individual cells are correct.

Future versions will combine the neural network with a constraint solver to guarantee valid solutions.

---

## Future Improvements

- Train only on blank cells
- Use convolutional neural networks (CNNs)
- Generate puzzles with unique solutions
- Add difficulty levels
- Combine ML predictions with backtracking
- Visualise training loss and accuracy

---

## Technologies

- Python
- NumPy
- PyTorch
- Git


