#!/usr/bin/env python3
"""Exact minimum set cover solver.

Reads T cases from stdin. Each case gives a universe size U, a number of
subsets M, then M subsets as ``k e1 ... ek`` with elements in [0, U).
Prints, per case, the exact minimum number of subsets whose union is the
whole universe, or -1 when covering is impossible.

Method: bitmask representation, duplicate/dominated subset removal,
forced (essential) subsets, a greedy upper bound, and iterative-deepening
branch-and-bound that branches on the uncovered element covered by the
fewest subsets. Standard library only, no network.
"""

import sys

sys.setrecursionlimit(10000)


def greedy_upper_bound(sets, uncovered):
    """Greedy cover of ``uncovered``; returns its size (assumes feasible)."""
    count = 0
    while uncovered:
        best_gain = 0
        best_mask = 0
        for s in sets:
            gain = (s & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_mask = s
        # Feasibility was checked beforehand, so best_gain >= 1 here.
        uncovered &= ~best_mask
        count += 1
    return count


def solve_case(universe, raw_masks):
    if universe <= 0:
        return 0
    full = (1 << universe) - 1

    # Drop empty subsets, mask off stray bits, and deduplicate.
    masks = {m & full for m in raw_masks}
    masks.discard(0)
    if not masks:
        return -1

    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    # Remove dominated subsets: if A is a subset of B, some optimal cover
    # uses B instead of A, so A can go. Largest first keeps the check cheap.
    ordered = sorted(masks, key=int.bit_count, reverse=True)
    sets = []
    for m in ordered:
        dominated = False
        for kept in sets:
            if m & kept == m:
                dominated = True
                break
        if not dominated:
            sets.append(m)

    # Per-element list of covering subsets.
    elem_sets = [[] for _ in range(universe)]
    for s in sets:
        rest = s
        while rest:
            low = rest & -rest
            elem_sets[low.bit_length() - 1].append(s)
            rest ^= low

    # Essential subsets: an element covered by exactly one subset forces
    # that subset into every cover.
    uncovered = full
    forced = 0
    for e in range(universe):
        if uncovered >> e & 1 and len(elem_sets[e]) == 1:
            uncovered &= ~elem_sets[e][0]
            forced += 1
    if not uncovered:
        return forced

    # Second greedy pass, rarest-element first: repeatedly take the subset
    # covering the hardest uncovered element that adds the most new
    # elements. A tighter upper bound means fewer budgets to refute.
    def rarest_greedy(uncovered):
        count = 0
        while uncovered:
            hardest = min(
                (e for e in range(universe) if uncovered >> e & 1),
                key=lambda e: len(elem_sets[e]),
            )
            best = max(elem_sets[hardest], key=lambda s: (s & uncovered).bit_count())
            uncovered &= ~best
            count += 1
        return count

    upper = forced + min(
        greedy_upper_bound(sets, uncovered), rarest_greedy(uncovered)
    )
    max_size = max(s.bit_count() for s in sets)
    lower = forced + -(-uncovered.bit_count() // max_size)

    # Packing lower bound data: elem_union[e] is every element sharing some
    # subset with e. A set of uncovered elements pairwise sharing no subset
    # needs that many distinct subsets, so a greedy maximal such packing
    # (rarest elements first, which blocks the fewest others) lower-bounds
    # any cover. This bound is strong exactly where the size bound is weak:
    # sparse instances with many small subsets.
    elem_union = [0] * universe
    for e in range(universe):
        merged = 0
        for s in elem_sets[e]:
            merged |= s
        elem_union[e] = merged
    packing_order = sorted(range(universe), key=lambda e: len(elem_sets[e]))

    def packing_bound(uncovered, budget):
        """True when a packing proves ``budget`` subsets cannot suffice."""
        available = uncovered
        packed = 0
        for e in packing_order:
            if available >> e & 1:
                packed += 1
                if packed > budget:
                    return True
                available &= ~elem_union[e]
                if not available:
                    break
        return False

    # Failed-state memo: uncovered mask -> largest budget already proven
    # insufficient for it, so equal-or-smaller budgets skip the re-search.
    failed = {}

    # Decision search: can ``uncovered`` be covered with ``budget`` subsets?
    def can_cover(uncovered, budget):
        if not uncovered:
            return True
        if budget <= 0:
            return False
        if failed.get(uncovered, -1) >= budget:
            return False
        if packing_bound(uncovered, budget):
            if budget > failed.get(uncovered, -1):
                failed[uncovered] = budget
            return False
        # Lower bound: even the best subset adds at most max_new elements.
        max_new = 0
        for s in sets:
            gain = (s & uncovered).bit_count()
            if gain > max_new:
                max_new = gain
                if gain == uncovered.bit_count():
                    break
        if max_new == 0 or -(-uncovered.bit_count() // max_new) > budget:
            return False
        if budget == 1:
            return max_new == uncovered.bit_count()

        # Branch on the uncovered element with the fewest covering subsets:
        # every cover must pick one of them, and few options means a narrow
        # search tree.
        branch_elem = -1
        branch_degree = len(sets) + 1
        rest = uncovered
        while rest:
            low = rest & -rest
            e = low.bit_length() - 1
            degree = len(elem_sets[e])
            if degree < branch_degree:
                branch_degree = degree
                branch_elem = e
                if degree <= 2:
                    break
            rest ^= low

        # Candidate subsets, best new coverage first; drop any candidate
        # whose new coverage is contained in another candidate's.
        candidates = []
        for s in elem_sets[branch_elem]:
            candidates.append(((s & uncovered).bit_count(), s))
        candidates.sort(key=lambda item: item[0], reverse=True)
        tried_new = []
        for _, s in candidates:
            new = s & uncovered
            if any(new & other == new for other in tried_new):
                continue
            tried_new.append(new)
            if can_cover(uncovered & ~s, budget - 1):
                return True
        if budget > failed.get(uncovered, -1):
            failed[uncovered] = budget
        return False

    for budget in range(lower, upper):
        if can_cover(uncovered, budget - forced):
            return budget
    return upper


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 0
    cases = data[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        if pos + 1 >= len(data):
            break
        universe = data[pos]
        subset_count = data[pos + 1]
        pos += 2
        masks = []
        for _ in range(subset_count):
            if pos >= len(data):
                break
            k = data[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                if pos >= len(data):
                    break
                element = data[pos]
                pos += 1
                if 0 <= element < universe:
                    mask |= 1 << element
            masks.append(mask)
        answers.append(str(solve_case(universe, masks)))
    sys.stdout.write("\n".join(answers))
    if answers:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
