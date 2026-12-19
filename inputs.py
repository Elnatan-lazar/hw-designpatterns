"""
Input types for the minimum-spanning-tree system (ADAPTER pattern + single dispatch).

Every input format is wrapped in an adapter that exposes ONE common interface (`Graph`):
    graph.vertices()   -> list of all vertices
    graph.edges()      -> iterator of (u, v, weight), each undirected edge once
    graph.neighbors(u) -> iterator of (v, weight)

The algorithms only use this interface, so they never know which input format was given.

The input type is detected automatically with `functools.singledispatch`:
`as_graph(x)` picks the adapter by the Python type of x - without any if/elif chain.
Adding a new input format = write one adapter class + one `@as_graph.register` function.

Programmer: Elnatan Lazar
"""

from abc import ABC, abstractmethod
from functools import singledispatch
from typing import Any, Hashable, Iterator, Tuple

Edge = Tuple[Hashable, Hashable, float]


class Graph(ABC):
    """The common interface that all the algorithms work with."""

    @abstractmethod
    def vertices(self) -> list:
        ...

    @abstractmethod
    def neighbors(self, u: Hashable) -> Iterator[Tuple[Hashable, float]]:
        ...

    def edges(self) -> Iterator[Edge]:
        """Each undirected edge once. Generic implementation, based on `neighbors`."""
        seen = set()
        for u in self.vertices():
            for v, w in self.neighbors(u):
                if (v, u) not in seen:
                    seen.add((u, v))
                    yield (u, v, w)


class AdjacencyDictGraph(Graph):
    """
    A graph given as a dict of dicts: {u: {v: weight, ...}, ...}.
    Vertices can be any hashable labels. The graph is undirected: it is enough to write each edge once.

    >>> g = AdjacencyDictGraph({"a": {"b": 1, "c": 4}, "b": {"c": 2}})
    >>> g.vertices()
    ['a', 'b', 'c']
    >>> sorted(g.neighbors("c"))
    [('a', 4), ('b', 2)]
    >>> list(g.edges())
    [('a', 'b', 1), ('a', 'c', 4), ('b', 'c', 2)]
    """

    def __init__(self, adjacency: dict):
        # Make the dict symmetric, so that every edge is visible from both of its endpoints.
        self._adj = {}
        for u, nbrs in adjacency.items():
            self._adj.setdefault(u, {})
            for v, w in nbrs.items():
                self._adj[u][v] = w
                self._adj.setdefault(v, {})[u] = w

    def vertices(self) -> list:
        return list(self._adj)

    def neighbors(self, u):
        return iter(self._adj[u].items())


class WeightMatrixGraph(Graph):
    """
    A graph given as a square weight matrix (list of lists). Vertices are 0..n-1.
    matrix[i][j] is the weight of edge {i,j}; 0 or None means "no edge".

    >>> g = WeightMatrixGraph([[0, 1, 4], [1, 0, 2], [4, 2, 0]])
    >>> g.vertices()
    [0, 1, 2]
    >>> list(g.neighbors(0))
    [(1, 1), (2, 4)]
    >>> list(g.edges())
    [(0, 1, 1), (0, 2, 4), (1, 2, 2)]
    """

    def __init__(self, matrix: list):
        n = len(matrix)
        if any(len(row) != n for row in matrix):
            raise ValueError("The weight matrix must be square")
        self._matrix = matrix

    def vertices(self) -> list:
        return list(range(len(self._matrix)))

    def neighbors(self, u):
        for v, w in enumerate(self._matrix[u]):
            if v != u and w:  # 0 / None = no edge
                yield (v, w)

    def edges(self):
        # More efficient than the generic version: read only the upper triangle.
        n = len(self._matrix)
        for u in range(n):
            for v in range(u + 1, n):
                w = self._matrix[u][v]
                if w:
                    yield (u, v, w)


# ---------- automatic detection of the input type ----------

@singledispatch
def as_graph(graph_input: Any) -> Graph:
    """
    Wrap the given input in the right adapter, chosen by its type.

    >>> type(as_graph({"a": {"b": 1}})).__name__
    'AdjacencyDictGraph'
    >>> type(as_graph([[0, 1], [1, 0]])).__name__
    'WeightMatrixGraph'
    >>> as_graph("hello")
    Traceback (most recent call last):
    ...
    TypeError: Unsupported input type: str
    """
    raise TypeError(f"Unsupported input type: {type(graph_input).__name__}")


@as_graph.register
def _(graph_input: Graph) -> Graph:
    return graph_input  # already a Graph


@as_graph.register
def _(graph_input: dict) -> Graph:
    return AdjacencyDictGraph(graph_input)


@as_graph.register(list)
@as_graph.register(tuple)
def _(graph_input) -> Graph:
    return WeightMatrixGraph(graph_input)


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())
