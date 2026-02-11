# Sudoku Project

A Sudoku toolkit with solving, puzzle generation, difficulty classification, and an interactive CLI. Uses backtracking (CSP), genetic algorithms (GA), and a Random Forest classifier for difficulty prediction.

## Features

- **Play Sudoku** – Interactive game with hints, undo, notes, and incorrect-cell highlighting
- **Solve puzzles** – Backtracking solver with optional solution-count check
- **Generate puzzles** – Genetic-algorithm-based generator with difficulty levels (easy, medium, hard, expert)
- **Compare solvers** – Benchmark CSP (backtracking) vs GA-based generation
- **Difficulty classifier** – ML model (Random Forest) trained on Kaggle-style data to predict puzzle difficulty
- **Visualization** – Matplotlib-based grid visualization

## Project structure

| Path                                       | Description                                                                              |
| ------------------------------------------ | ---------------------------------------------------------------------------------------- |
| `sudoku2.py`                               | Main script: `Sudoku` class, `SudokuGeneratorGA`, CSP/GA comparison, classifier, and CLI |
| `data/sudoku.csv`                          | CSV dataset for training the difficulty classifier                                       |
| `sudoku_classifier_kaggle.pkl`             | Saved trained classifier (created if missing)                                            |
| `sudoku_features.npy`, `sudoku_labels.npy` | Precomputed feature/label arrays for experiments                                         |

## Requirements

- Python 3.x
- `numpy`, `matplotlib`, `scikit-learn`, `pandas`, `tqdm`

Install with:

```bash
pip install numpy matplotlib scikit-learn pandas tqdm
```

## How to run

From the **sudoku** folder:

```bash
cd sudoku
python sudoku2.py
```

You’ll get a main menu:

1. **Play Sudoku** – Play interactively (make moves, hints, undo, check solution)
2. **Analyze and solve your puzzle** – Load/enter a puzzle and solve or analyze it
3. **Compare CSP vs GA solvers** – Run benchmarks on generated puzzles (choose difficulty and number of puzzles)
4. **Exit**

The first time you use the classifier, it may train and save `sudoku_classifier_kaggle.pkl` if the file is missing or invalid.

## Difficulty levels (generator)

- **Easy** – ~36–45 clues
- **Medium** – ~28–35 clues
- **Hard** – ~22–27 clues
- **Expert** – ~17–21 clues

## License / context

Part of the AI course portfolio (see root `README.md`). Presentation materials: `AAI-SP25 SUDOKU.pptx`.
