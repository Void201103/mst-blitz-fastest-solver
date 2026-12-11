# Minimum Spanning Tree Blitz — fastest exact solver.
#
# Reads one undirected weighted graph and writes the exact total weight
# of its minimum spanning tree, or -1 when the graph is not connected.
#
# Input channel (per the kit's RULES.txt): the graph file is the only
# file in /input, named <id>.in; the answer goes to /output/<id>.out.
# When /input is absent (local runs / the brief's stdin form), read from
# standard input and print the answer to standard output instead.
#
# Algorithm: Kruskal on edges packed into single integers, with an
# iterative union-find (path halving + union by size).  Packing
# (weight << 32) | (u << 16) | v makes the sort compare plain ints in C,
# which is much faster than sorting (weight, u, v) tuples.  Vertex ids
# fit in 16 bits because n <= 50000 < 65536.  Weights are exact Python
# ints (up to 2**62 - 1, totals past 2**63), never floats.
#
# For dense graphs (m >> n) a full sort is wasteful: the MST is found
# after popping only a fraction of the edges, so heapify the packed
# keys once and pop in increasing order until n - 1 edges are taken.
# For sparse graphs a plain sort is cheaper than popping every edge.
# When all weights fit in a small range, counting sort by weight
# replaces the comparison sort entirely.

import os
import sys
from heapq import heapify, heappop


def solve_from_bytes(data):
    nums = data.split()
    if not nums:
        return -1
    n = int(nums[0])
    m = int(nums[1]) if len(nums) > 1 else 0
    if n <= 1:
        return 0
    if m == 0:
        return -1
    # Pack the edges, dropping loops (u == v can never join the tree).
    it = map(int, nums[2:])
    keys = []
    append = keys.append
    for u, v, w in zip(it, it, it):
        if u != v:
            append((w << 32) | (u << 16) | v)
    if not keys:
        return -1
    need = n - 1
    par = list(range(n))
    sz = [1] * n
    total = 0
    taken = 0
    # Dense graphs: pop from a heap until the tree is complete, instead
    # of paying for a full sort when only a fraction of the edges is used.
    if len(keys) > 4 * need:
        heapify(keys)
        pop = heappop
        while taken < need:
            if not keys:
                return -1
            k = pop(keys)
            w = k >> 32
            u = (k >> 16) & 0xFFFF
            v = k & 0xFFFF
            x = u
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            u = x
            x = v
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            v = x
            if u != v:
                if sz[u] < sz[v]:
                    u, v = v, u
                par[v] = u
                sz[u] += sz[v]
                total += w
                taken += 1
        return total
    # Small weight range: counting sort by weight beats a comparison sort.
    maxw = max(keys) >> 32
    if maxw <= 4096:
        buckets = [[] for _ in range(maxw + 1)]
        for k in keys:
            buckets[k >> 32].append(k)
        ordered = [k for b in buckets for k in b]
    else:
        keys.sort()
        ordered = keys
    for k in ordered:
        w = k >> 32
        u = (k >> 16) & 0xFFFF
        v = k & 0xFFFF
        x = u
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        u = x
        x = v
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        v = x
        if u != v:
            if sz[u] < sz[v]:
                u, v = v, u
            par[v] = u
            sz[u] += sz[v]
            total += w
            taken += 1
            if taken == need:
                return total
    return -1


def main():
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    in_files = [nm for nm in names if nm.endswith(".in")]
    if in_files:
        in_name = in_files[0]
        stem = in_name[:-3]
        with open(os.path.join(in_dir, in_name), "rb") as f:
            data = f.read()
        ans = solve_from_bytes(data)
        with open(os.path.join(out_dir, stem + ".out"), "wb") as f:
            f.write(str(ans).encode())
    else:
        data = sys.stdin.buffer.read()
        ans = solve_from_bytes(data)
        sys.stdout.write(str(ans) + "\n")


if __name__ == "__main__":
    main()
