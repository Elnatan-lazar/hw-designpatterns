"""
Output types for the minimum-spanning-tree system (like outputtypes2.py in the lecture).

Each output type is a class with two class-methods:
  * create_builder()          - which TreeBuilder the algorithm should use.
                                This is how the output type saves work: an output that
                                needs only the weight gets a builder that keeps only the weight.
  * extract_output(builder, tree) - turn the finished tree into the requested output.

Adding a new output type = one new small class. No if-statements anywhere.

Programmer: Elnatan Lazar
"""

from abc import ABC
from builders import TreeBuilder, TreeKeepingWeight, TreeKeepingEdges


class OutputType(ABC):
    @classmethod
    def create_builder(cls) -> TreeBuilder:
        raise NotImplementedError("Choose a specific output type")

    @classmethod
    def extract_output(cls, builder: TreeBuilder, tree):
        raise NotImplementedError("Choose a specific output type")


# ---------- outputs that need only the weight ----------

class Weight(OutputType):
    """The total weight of the minimum spanning tree (the edges are not stored at all)."""

    @classmethod
    def create_builder(cls) -> TreeBuilder:
        return TreeKeepingWeight()

    @classmethod
    def extract_output(cls, builder, tree):
        return builder.weight(tree)


# ---------- outputs that need the edges ----------

class EdgeList(OutputType):
    """The list of edges (u, v, weight) in the tree, in the order the algorithm chose them."""

    @classmethod
    def create_builder(cls) -> TreeBuilder:
        return TreeKeepingEdges()

    @classmethod
    def extract_output(cls, builder, tree):
        return cls.extract_output_from_edges(builder.edges(tree))

    @classmethod
    def extract_output_from_edges(cls, edges: list):
        return edges


class TreeGraph(EdgeList):
    """The tree as a graph - an adjacency dict {u: {v: weight}} (can be used again as an input!)."""

    @classmethod
    def extract_output_from_edges(cls, edges: list):
        tree = {}
        for u, v, w in edges:
            tree.setdefault(u, {})[v] = w
            tree.setdefault(v, {})[u] = w
        return tree
