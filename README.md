# Dominoes

A computer vision project to count dominoes and pips in images using OpenCV.

## Features

- Domino detection using perspective transformation.
- Pip counting on each detected domino.
- Visualization of results.

## Development Environment

This project uses [uv](https://github.com/astral-sh/uv) for dependency management and project isolation.

### Prerequisites

- Install `uv`: `curl -LsSf https://astral.sh/uv/install.sh | sh`

### Getting Started

1.  **Install dependencies and set up virtual environment:**

    ```bash
    uv sync
    ```

2.  **Run the analysis:**

    ```bash
    uv run python domino_counter.py
    ```

3.  **Lint and format code:**
    ```bash
    uv run ruff check . --fix
    uv run ruff format .
    ```

## Project Structure

- `domino_counter.py`: Main script for domino analysis.
- `data/`: Source images for processing.
- `output/`: Generated visualizations and masks.
- `pyproject.toml`: Project configuration and dependencies.
