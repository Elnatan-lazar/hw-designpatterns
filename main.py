"""
Minimum spanning tree - a system with several inputs, outputs and algorithms,
built with the design patterns from the lecture (see 50-flyweight.py):

  * STRATEGY  - the algorithm (kruskal / prim) is a function passed as a parameter.
  * ADAPTER   - every input format is wrapped in a common `Graph` interface (inputs.py),
                chosen automatically by type with `functools.singledispatch`.
  * FLYWEIGHT - a TreeBuilder (builders.py) holds the "how to store the tree" behaviour,
                separately from the tree data, exactly like the Binner in the lecture.
  * The output type (outputtypes.py) chooses the builder, so if only the weight is needed,
    the edges are never stored.

If the graph is not connected, the result is a minimum spanning FOREST.

Programmer: Elnatan Lazar
"""

import heapq
import itertools
from typing import Callable

from inputs import Graph, as_graph
from builders import TreeBuilder
import outputtypes as out


def spanning_tree(algorithm: Callable, graph, outputtype: type = out.EdgeList):
    """
    Compute a minimum spanning tree of `graph` with the given algorithm,
    and return it in the format given by `outputtype`.
    The input format (adjacency dict / weight matrix) is detected automatically.

    The same graph in the two input formats (a=0, b=1, c=2, d=3):
    >>> adj = {"a": {"b": 4, "c": 1}, "b": {"c": 2, "d": 5}, "c": {"d": 8}}
    >>> mat = [[0, 4, 1, 0],
    ...        [4, 0, 2, 5],
    ...        [1, 2, 0, 8],
    ...        [0, 5, 8, 0]]

    All 2 inputs x 2 algorithms x 3 outputs:
    >>> spanning_tree(kruskal, adj, out.Weight)
    8
    >>> spanning_tree(kruskal, adj, out.EdgeList)
    [('a', 'c', 1), ('b', 'c', 2), ('b', 'd', 5)]
    >>> spanning_tree(kruskal, adj, out.TreeGraph)
    {'a': {'c': 1}, 'c': {'a': 1, 'b': 2}, 'b': {'c': 2, 'd': 5}, 'd': {'b': 5}}

    >>> spanning_tree(kruskal, mat, out.Weight)
    8
    >>> spanning_tree(kruskal, mat, out.EdgeList)
    [(0, 2, 1), (1, 2, 2), (1, 3, 5)]
    >>> spanning_tree(kruskal, mat, out.TreeGraph)
    {0: {2: 1}, 2: {0: 1, 1: 2}, 1: {2: 2, 3: 5}, 3: {1: 5}}

    >>> spanning_tree(prim, adj, out.Weight)
    8
    >>> spanning_tree(prim, adj, out.EdgeList)
    [('a', 'c', 1), ('c', 'b', 2), ('b', 'd', 5)]
    >>> spanning_tree(prim, adj, out.TreeGraph)
    {'a': {'c': 1}, 'c': {'a': 1, 'b': 2}, 'b': {'c': 2, 'd': 5}, 'd': {'b': 5}}

    >>> spanning_tree(prim, mat, out.Weight)
    8
    >>> spanning_tree(prim, mat, out.EdgeList)
    [(0, 2, 1), (2, 1, 2), (1, 3, 5)]
    >>> spanning_tree(prim, mat, out.TreeGraph)
    {0: {2: 1}, 2: {0: 1, 1: 2}, 1: {2: 2, 3: 5}, 3: {1: 5}}

    The default output is the edge list:
    >>> spanning_tree(prim, {1: {2: 7}})
    [(1, 2, 7)]

    A TreeGraph output is itself an adjacency dict, so it can be used as an input:
    >>> spanning_tree(kruskal, spanning_tree(prim, mat, out.TreeGraph), out.Weight)
    8
    """
    graph = as_graph(graph)                    # ADAPTER: detect the input type automatically
    builder = outputtype.create_builder()      # FLYWEIGHT: the output type chooses how to store the tree
    tree = algorithm(builder, graph)           # STRATEGY: the algorithm is a parameter
    return outputtype.extract_output(builder, tree)


def kruskal(builder: TreeBuilder, graph: Graph):
    """
    Kruskal's algorithm: go over the edges from light to heavy,
    and take an edge if it connects two different components (checked with union-find).

    >>> from builders import TreeKeepingWeight, TreeKeepingEdges
    >>> g = as_graph([[0, 3, 1], [3, 0, 1], [1, 1, 0]])
    >>> kruskal(TreeKeepingWeight(), g)
    [2]
    >>> kruskal(TreeKeepingEdges(), g)
    ([2], [(0, 2, 1), (1, 2, 1)])
    """
    tree = builder.new_tree()
    vertices = graph.vertices()
    parent = {v: v for v in vertices}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]  # path halving
            v = parent[v]
        return v

    edges_needed = len(vertices) - 1
    for u, v, w in sorted(graph.edges(), key=lambda edge: edge[2]):
        if edges_needed <= 0:
            break  # the tree is complete - no need to look at the other edges
        root_u, root_v = find(u), find(v)
        if root_u != root_v:
            parent[root_u] = root_v
            builder.add_edge(tree, u, v, w)
            edges_needed -= 1
    return tree


def prim(builder: TreeBuilder, graph: Graph):
    """
    Prim's algorithm: grow the tree from a start vertex; each time add the lightest edge
    that leaves the tree (found with a min-heap). If the graph is not connected,
    start again from an unvisited vertex (so the result is a spanning forest).

    >>> from builders import TreeKeepingWeight, TreeKeepingEdges
    >>> g = as_graph([[0, 3, 1], [3, 0, 1], [1, 1, 0]])
    >>> prim(TreeKeepingWeight(), g)
    [2]
    >>> prim(TreeKeepingEdges(), g)
    ([2], [(0, 2, 1), (2, 1, 1)])
    """
    tree = builder.new_tree()
    visited = set()
    counter = itertools.count()  # tie-breaker, so the heap never compares vertex labels
    for start in graph.vertices():
        if start in visited:
            continue
        visited.add(start)
        heap = [(w, next(counter), start, v) for v, w in graph.neighbors(start)]
        heapq.heapify(heap)
        while heap:
            w, _, u, v = heapq.heappop(heap)
            if v in visited:
                continue
            visited.add(v)
            builder.add_edge(tree, u, v, w)
            for x, wx in graph.neighbors(v):
                if x not in visited:
                    heapq.heappush(heap, (wx, next(counter), v, x))
    return tree


if __name__ == '__main__':
    import doctest
    import inputs, builders
    for module in (inputs, builders, None):
        print(doctest.testmod(module))
