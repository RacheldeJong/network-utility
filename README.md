# network-utility

Code to compute network utility metrics comparing the original graph and an anonymized network obtained by deleting edges.

## Features

- Reads original graph files in `.nauty` or space-separated `.csv` edge-list format
- Reads deleted-edge lists in CSV format
- Computes structural metrics such as:
  - Edge count
  - Clustering coefficient
  - Fraction of nodes in the largest connected component 
  - Diameter and average path length
  - Overlap in top-k most central nodes according to betweeness, closeness, and degree centrality
  - Community similarity
- Exports metrics to CSV
- Exports a plot visualizing the differences

## Requirements

Install the required Python packages before running:

```bash
pip install python-igraph pandas numpy matplotlib seaborn scikit-learn
```

## Usage

```bash
python utility.py <network-file> <deleted-edges-file> [-k 100] [-r 20]
```

Example:

```bash
python utility.py ./datasets/calls.nauty ./delete/calls-delete-nauty
```

This will automatically generate:
- CSV output: `output_csv/calls-delete-nauty.csv`
- Plot output: `output_figure/calls-delete-nauty.pdf`

## Input formats

### Original network

- `.nauty` format: adjacency list format used by nauty/Traces and the ANO-NET package
- `.csv` format: space-separated edge list where each line contains `src dst`

### Deleted edges

- CSV-style edge list with comma-separated values per line, e.g. `src,trgt`
- Also works with ANO-NET output
- Lines with fewer than two values are ignored

## Output

- CSV metrics written to the `./output_csv/` folder
- Plot saved to `/output_figure/` folder

## Notes

- The script uses `argparse` for command-line handling
- The default top-`k` for centrality overlap is `100`
- The default number of community detection repeats is `20`
- The plot includes a horizontal threshold line at `5%`

## Example files

- `datasets/` contains example input networks
- `delete/` contains example deleted-edge files
