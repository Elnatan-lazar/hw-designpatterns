"""
Unit tests for the minimum-spanning-tree system.

Programmer: Elnatan Lazar
"""
import itertools
import random

import pytest

from main import spanning_tree, kruskal, prim
from builders import TreeKeepingWeight
from inputs import as_graph
import outputtypes as out

ALGORITHMS = [kruskal, prim]
OUTPUTS = [out.Weight, out.EdgeList, out.TreeGraph]

ADJ = {"a": {"b": 4, "c": 1}, "b": {"c": 2, "d": 5}, "c": {"d": 8}}
MAT = [[0, 4, 1, 0],
       [4, 0, 2, 5],
       [1, 2, 0, 8],
       [0, 5, 8, 0]]


# ---------- helpers ----------

def random_matrix(n: int, p: float, seed: int) -> list:
    """A random symmetric weight matrix: each edge exists with probability p."""
    rng = random.Random(seed)
    m = [[0] * n for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        if rng.random() < p:
            m[i][j] = m[j][i] = rng.randint(1, 100)
    return m


def matrix_to_adj(m: list) -> dict:
    return {i: {j: w for j, w in enumerate(row) if w and j != i} for i, row in enumerate(m)}


def num_components(vertices, edges) -> int:
    parent = {v: v for v in vertices}
    def find(v):
        while parent[v] != v:
            v = parent[v]
        return v
    for u, v, _ in edges:
        parent[find(u)] = find(v)
    return len({find(v) for v in vertices})


def check_spanning_forest(m: list, edges: list):
    """The edges are real graph edges, there is no cycle, and the components are the graph's components."""
    n = len(m)
    for u, v, w in edges:
        assert m[u][v] == w
    graph_edges = [(i, j, m[i][j]) for i, j in itertools.combinations(range(n), 2) if m[i][j]]
    c = num_components(range(n), graph_edges)
    assert len(edges) == n - c                         # a forest with c trees has n-c edges
    assert num_components(range(n), edges) == c        # ... and it connects every component


# ---------- all 2 x 2 x 3 combinations ----------

EXPECTED = {
    out.Weight: (8, 8),
    out.TreeGraph: (
        {"a": {"c": 1}, "b": {"c": 2, "d": 5}, "c": {"a": 1, "b": 2}, "d": {"b": 5}},
        {0: {2: 1}, 1: {2: 2, 3: 5}, 2: {0: 1, 1: 2}, 3: {1: 5}},
    ),
}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("outputtype", OUTPUTS)
@pytest.mark.parametrize("input_index", [0, 1], ids=["adjacency-dict", "weight-matrix"])
def test_all_combinations(algorithm, outputtype, input_index):
    graph = [ADJ, MAT][input_index]
    result = spanning_tree(algorithm, graph, outputtype)
    if outputtype is out.EdgeList:
        undirected = {frozenset((u, v)) for u, v, _ in result}
        expected = [{"a", "c"}, {"b", "c"}, {"b", "d"}] if input_index == 0 else [{0, 2}, {1, 2}, {1, 3}]
        assert undirected == {frozenset(e) for e in expected}
    else:
        assert result == EXPECTED[outputtype][input_index]


# ---------- the output type decides what is stored ----------

def test_weight_output_does_not_store_edges():
    builder = out.Weight.create_builder()
    assert type(builder) is TreeKeepingWeight          # keeps only a number
    assert kruskal(builder, as_graph(MAT)) == [8]


# ---------- edge cases ----------

@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_edge_cases(algorithm):
    assert spanning_tree(algorithm, {}, out.Weight) == 0                   # empty graph
    assert spanning_tree(algorithm, [], out.EdgeList) == []                # empty matrix
    assert spanning_tree(algorithm, [[0]], out.EdgeList) == []             # one vertex
    assert spanning_tree(algorithm, {"x": {}}, out.TreeGraph) == {}
    assert spanning_tree(algorithm, {1: {2: -3, 3: 1}, 2: {3: -1}}, out.Weight) == -4  # negative weights
    # disconnected graph -> spanning forest
    forest = {1: {2: 5}, 3: {4: 7}, 5: {}}
    assert spanning_tree(algorithm, forest, out.Weight) == 12
    assert len(spanning_tree(algorithm, forest, out.EdgeList)) == 2
    # equal weights: any spanning tree is minimal
    square = [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
    assert spanning_tree(algorithm, square, out.Weight) == 3


def test_bad_inputs():
    with pytest.raises(TypeError):
        spanning_tree(kruskal, "not a graph")
    with pytest.raises(TypeError):
        spanning_tree(kruskal, 5)
    with pytest.raises(ValueError):
        spanning_tree(prim, [[0, 1], [1, 0, 3]])  # not square


# ---------- large random graphs ----------

@pytest.mark.parametrize("seed", range(20))
def test_random_graphs(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 60)
    m = random_matrix(n, p=rng.choice([0.05, 0.2, 0.8]), seed=seed)
    adj = matrix_to_adj(m)
    weights = set()
    for algorithm in ALGORITHMS:
        for graph in (m, adj):
            weights.add(spanning_tree(algorithm, graph, out.Weight))
            edges = spanning_tree(algorithm, graph, out.EdgeList)
            check_spanning_forest(m, edges)
            assert sum(w for _, _, w in edges) == spanning_tree(algorithm, graph, out.Weight)
    assert len(weights) == 1  # all 4 combinations agree on the minimum weight


@pytest.mark.parametrize("seed", range(5))
def test_random_against_networkx(seed):
    nx = pytest.importorskip("networkx")
    m = random_matrix(200, p=0.1, seed=seed)
    g = nx.Graph()
    g.add_nodes_from(range(200))
    g.add_weighted_edges_from((i, j, m[i][j]) for i in range(200) for j in range(i + 1, 200) if m[i][j])
    expected = nx.minimum_spanning_tree(g).size(weight="weight")
    for algorithm in ALGORITHMS:
        assert spanning_tree(algorithm, m, out.Weight) == expected
        assert spanning_tree(algorithm, matrix_to_adj(m), out.Weight) == expected
