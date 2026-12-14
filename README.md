# Project 1: Bank Marketing Classification

Author: Yeabsira Tesfaye Assefa
Course: T504 Machine Learning

## Files

- main.py: data inspection, preprocessing, model comparison,
  hyperparameter tuning, and final test evaluation.
- bank.csv: dataset used by the program.
- requirements.txt: Python packages and versions.
- results/: saved result tables and plots.

## Setup and execution

Open a terminal in the folder containing main.py.

Create a virtual environment:
    python3 -m venv .venv

Activate it on macOS/Linux:
    source .venv/bin/activate

Or activate it on Windows PowerShell:
    .venv\Scripts\Activate.ps1

Install the dependencies:
    python -m pip install -r requirements.txt

Run the program:
    python main.py

Close each plot window to allow the program to continue.
The program prints results and saves CSV tables and PNG
figures in the results folder. Existing outputs are overwritten.

## Expected results

Selected model: Random forest
Mean cross-validation F1: approximately 0.383
Final test F1: approximately 0.388

## Dataset

UCI Bank Marketing, using bank.csv:
https://doi.org/10.24432/C5K306

The target is y. Call duration is excluded from the predictors.
## Dataset

Moro, S., Rita, P., & Cortez, P. (2014).
Bank Marketing [Dataset]. UCI Machine Learning Repository.

Source: https://doi.org/10.24432/C5K306
License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
