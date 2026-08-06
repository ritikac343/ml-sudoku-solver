import random
import numpy as np

def pattern(r, c):
    return (3 * (r % 3) + r // 3 + c) % 9

def shuffle(seq):
    return random.sample(seq, len(seq))


# creates completed sudokus
def generate_solution():
    base = range(3)
    rows  = [g * 3 + r for g in shuffle(list(base)) for r in shuffle(list(base))]
    cols = [g * 3 + c for g in shuffle(list(base)) for c in shuffle(list(base))]
    nums = shuffle(list(range(1,10)))

    board = np.array([
        [nums[pattern(r, c)] for c in cols] 
        for r in rows
        ])
    
    return board


# removes numbers randomly to create a sudoku puzzle
def make_puzzle(solution, blanks=45):
    puzzle = solution.copy()
    positions = [(r,c) for r in range(9) for c in range(9)]
    for r, c in random.sample(positions, blanks):
        puzzle[r, c] = 0
    return puzzle

# creates training data with anywhere between 30 & 60 blanks in each puzzle
def generate_dataset(n=1000):
    x = []
    y = []

    for _ in range(n):
        solutuion = generate_solution()
        blanks= random.randint(30, 60)
        puzzle = make_puzzle(solutuion, blanks)

        x.append(puzzle)
        y.append(solutuion)

    return np.array(x), np.array(y)
    
if __name__ == "__main__":
    X, y = generate_dataset(n=100000)

    np.save("data/X.npy", X)
    np.save("data/y.npy", y)

    print("Saved data/X.npy and data/y.npy")
    print("Example puzzle:")
    print(X[0])
    print("Solution:")
    print(y[0])