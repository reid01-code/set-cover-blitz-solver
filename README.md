# Set Cover Blitz Solver

An exact minimum set cover solver in pure Python (standard library only, no network). It reads T cases from stdin and prints the smallest number of subsets covering the whole universe per case, or -1 when covering is impossible, using bitmask branch-and-bound with dominated-subset removal, essential subsets, a greedy upper bound, and size plus packing lower bounds. Validated against brute force on hundreds of random small instances.

## Run

```sh
python3 main.py < sample.txt
```
