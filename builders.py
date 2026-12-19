"""
Tree builders (FLYWEIGHT pattern, like the "Binner" in the lecture's 50-flyweight.py).

An MST algorithm builds the tree incrementally: it creates an empty tree and adds edges to it.
A TreeBuilder is an object that knows HOW to store the tree:
  * TreeKeepingWeight - stores only the total weight (a single number). Cheapest.
  * TreeKeepingEdges  - stores the total weight AND the list of edges.

The tree itself ("TreeData") is a plain, light-weight object; all the behaviour lives in the builder.
The shared behaviour (the builder) is separated from the per-tree data, so one builder object
can serve any number of trees - this is the Flyweight pattern.

The output type chooses the builder, so when only the weight is needed, no edge list is ever built.

Programmer: Elnatan Lazar
"""

from abc import ABC, abstractmethod
from typing import Any, Hashable

TreeData = Any


class TreeBuilder(ABC):

    @abstractmethod
    def new_tree(self) -> TreeData:
        """Create a new empty tree."""

    @abstractmethod
    def add_edge(self, tree: TreeData, u: Hashable, v: Hashable, weight: float) -> TreeData:
        """Add the edge {u,v} to the tree and return the tree."""

    @abstractmethod
    def weight(self, tree: TreeData) -> float:
        """Total weight of the edges in the tree."""


class TreeKeepingWeight(TreeBuilder):
    """
    The tree is just a one-element list [total weight].

    >>> b = TreeKeepingWeight()
    >>> t = b.new_tree()
    >>> t = b.add_edge(t, "a", "b", 3)
    >>> t = b.add_edge(t, "b", "c", 4)
    >>> b.weight(t)
    7
    """

    def new_tree(self):
        return [0]

    def add_edge(self, tree, u, v, weight):
        tree[0] += weight
        return tree

    def weight(self, tree):
        return tree[0]


class TreeKeepingEdges(TreeKeepingWeight):
    """
    The tree is a pair ([total weight], [edges]).

    >>> b = TreeKeepingEdges()
    >>> t = b.new_tree()
    >>> t = b.add_edge(t, "a", "b", 3)
    >>> t = b.add_edge(t, "b", "c", 4)
    >>> b.weight(t), b.edges(t)
    (7, [('a', 'b', 3), ('b', 'c', 4)])
    """

    def new_tree(self):
        return ([0], [])

    def add_edge(self, tree, u, v, weight):
        total, edges = tree
        total[0] += weight
        edges.append((u, v, weight))
        return tree

    def weight(self, tree):
        return tree[0][0]

    def edges(self, tree) -> list:
        return tree[1]


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())
