import os
import tempfile
import unittest

import numpy
import pandas

import multixrank
from multixrank.TransitionMatrix import TransitionMatrix


class DirectedTestCase(unittest.TestCase):
    """Temporary working directory and file helper for the directed-edge tests"""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wdir = self.tmpdir.name

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_file(self, relpath, content):
        abspath = os.path.join(self.wdir, relpath)
        os.makedirs(os.path.dirname(abspath), exist_ok=True)
        with open(abspath, "w") as fout:
            fout.write(content)
        return abspath


class TestDirectedEdges(DirectedTestCase):
    """Tests for directed multiplex and bipartite edge handling (default convention: edge_direction=source_target)."""

    def test_directed_monoplex_walks_forward(self):
        """Directed edges A -> B and A -> C must propagate probability forward from A, not backward."""
        self._write_file("m1/l1.tsv", "A\tB\nA\tC\n")
        self._write_file("seeds_A.txt", "A\n")
        self._write_file("seeds_B.txt", "B\n")

        cfg_a = self._write_file(
            "cfg_A.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers:\n"
            "            - m1/l1.tsv\n"
            "        graph_type: [10]\n"
            "seed: seeds_A.txt\n",
        )
        m_a = multixrank.Multixrank(config=cfg_a, wdir=self.wdir)
        tm = TransitionMatrix(
            m_a.multiplexall_obj,
            m_a.bipartiteall_obj.bipartite_matrix,
            m_a.lamb,
        ).transition_matrixcoo.toarray()

        # Nodes are sorted: [A, B, C]. Column 0 (source A) must transition to B (row 1) and C (row 2).
        expected_tm = numpy.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ]
        )
        numpy.testing.assert_allclose(tm, expected_tm, atol=1e-12)

        df_a = m_a.random_walk_rank().set_index("node")["score"]
        # Exact steady-state for p = (1-r)*M*p + r*p0 with r=0.7:
        # p(A) = 0.7, p(B) = p(C) = 0.3 * 0.5 * 0.7 = 0.105
        self.assertAlmostEqual(df_a["A"], 0.7, places=9)
        self.assertAlmostEqual(df_a["B"], 0.105, places=9)
        self.assertAlmostEqual(df_a["C"], 0.105, places=9)

        # Starting from sink B must NOT propagate backward to A or C.
        cfg_b = self._write_file(
            "cfg_B.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers:\n"
            "            - m1/l1.tsv\n"
            "        graph_type: [10]\n"
            "seed: seeds_B.txt\n",
        )
        m_b = multixrank.Multixrank(config=cfg_b, wdir=self.wdir)
        df_b = m_b.random_walk_rank().set_index("node")["score"]
        self.assertAlmostEqual(df_b["B"], 0.7, places=9)
        self.assertAlmostEqual(df_b["A"], 0.0, places=9)
        self.assertAlmostEqual(df_b["C"], 0.0, places=9)

    def test_directed_weighted_multiplex_walks_forward(self):
        """Directed weighted edges A -> B (3.0) and A -> C (1.0) must split flow 3:1 forward."""
        self._write_file("m1/l1.tsv", "A\tB\t3.0\nA\tC\t1.0\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers:\n"
            "            - m1/l1.tsv\n"
            "        graph_type: [11]\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        df = m.random_walk_rank().set_index("node")["score"]
        self.assertAlmostEqual(df["A"], 0.7, places=9)
        self.assertAlmostEqual(df["B"], 0.3 * 0.75 * 0.7, places=9)
        self.assertAlmostEqual(df["C"], 0.3 * 0.25 * 0.7, places=9)

    def test_directed_multilayer_multiplex_walks_forward(self):
        """Directed layer in a multi-layer multiplex must propagate forward and stay column-stochastic."""
        # Layer 1 (directed): A -> B; Layer 2 (undirected): A - C
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m1/l2.tsv", "A\tC\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers:\n"
            "            - m1/l1.tsv\n"
            "            - m1/l2.tsv\n"
            "        delta: 0.5\n"
            "        graph_type: [10, 00]\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        tm = TransitionMatrix(
            m.multiplexall_obj,
            m.bipartiteall_obj.bipartite_matrix,
            m.lamb,
        ).transition_matrixcoo.toarray()

        # Every column must sum to 1 (inter-layer delta=0.5 prevents dangling nodes).
        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(6), atol=1e-12)

        # In layer 1 (indices 0=A, 1=B, 2=C), A -> B must have positive transition tm[1, 0],
        # while reverse B -> A (tm[0, 1]) must be zero.
        self.assertGreater(tm[1, 0], 0.0)
        self.assertAlmostEqual(tm[0, 1], 0.0, places=12)

        df = m.random_walk_rank()
        self.assertAlmostEqual(df["score"].sum(), 1.0, places=9)
        l1_scores = df.loc[df["layer"] == "m1/l1.tsv"].set_index("node")["score"]
        self.assertGreater(l1_scores["B"], 0.0)

    def test_directed_monoplex_with_bipartite_is_column_stochastic(self):
        """Directed monoplex connected via bipartite must have unit column sums and total score 1."""
        # m1 (directed): A -> B (A: in=0, out=1; B: in=1, out=0)
        # m2 (undirected): X - Y
        # bipartite (undirected): A - X, B - Y
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "A\tX\nB\tY\n")
        self._write_file("seeds.txt", "B\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "        graph_type: [10]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 00}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        tm = TransitionMatrix(
            m.multiplexall_obj,
            m.bipartiteall_obj.bipartite_matrix,
            m.lamb,
        ).transition_matrixcoo.toarray()

        # Column sums must all be 1.0 (not [0.5, 1.5, 1.0, 1.0]).
        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(4), atol=1e-12)
        # B (col 1) has out-degree 0 in m1, so it must not transition to A (row 0)
        # and must put full probability 1.0 onto bipartite neighbor Y (row 3).
        self.assertAlmostEqual(tm[0, 1], 0.0, places=12)
        self.assertAlmostEqual(tm[3, 1], 1.0, places=12)

        df = m.random_walk_rank()
        self.assertAlmostEqual(df["score"].sum(), 1.0, places=9)

    def test_directed_multilayer_delta_zero_with_bipartite_is_column_stochastic(self):
        """With L > 1 and delta = 0, a directed sink with bipartite links must still sum to 1."""
        # m1 (L=2, delta=0): layer 1 directed A -> B (B has out-degree 0), layer 2 undirected A - B
        # m2 (undirected): X - Y
        # bipartite: B - X
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m1/l2.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "B\tX\n")
        self._write_file("seeds.txt", "B\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv, m1/l2.tsv]\n"
            "        delta: 0\n"
            "        graph_type: [10, 00]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 00}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        tm = TransitionMatrix(
            m.multiplexall_obj,
            m.bipartiteall_obj.bipartite_matrix,
            m.lamb,
        ).transition_matrixcoo.toarray()

        # All 6 states (A@l1, B@l1, A@l2, B@l2, X, Y) have outgoing edges, so every column must sum to 1.
        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(6), atol=1e-12)
        df = m.random_walk_rank()
        self.assertAlmostEqual(df["score"].sum(), 1.0, places=9)

    def test_directed_bipartite_walks_forward_only(self):
        """Directed bipartite m1 -> m2 must allow m1 -> m2 flow and block m2 -> m1 flow."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "A\tX\n")
        self._write_file("seeds_A.txt", "A\n")
        self._write_file("seeds_X.txt", "X\n")

        cfg_a = self._write_file(
            "cfg_A.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "        graph_type: [00]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 10}\n"
            "seed: seeds_A.txt\n",
        )
        m_a = multixrank.Multixrank(config=cfg_a, wdir=self.wdir)
        df_a = m_a.random_walk_rank().set_index("node")["score"]
        self.assertAlmostEqual(df_a.sum(), 1.0, places=9)
        self.assertGreater(df_a["X"], 0.0)
        self.assertGreater(df_a["Y"], 0.0)

        cfg_x = self._write_file(
            "cfg_X.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "        graph_type: [00]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 10}\n"
            "seed: seeds_X.txt\n",
        )
        m_x = multixrank.Multixrank(config=cfg_x, wdir=self.wdir)
        df_x = m_x.random_walk_rank().set_index("node")["score"]
        self.assertAlmostEqual(df_x.sum(), 1.0, places=9)
        self.assertAlmostEqual(df_x["A"], 0.0, places=9)
        self.assertAlmostEqual(df_x["B"], 0.0, places=9)

    def test_multiplex_graph_and_digraph_separate_directed_layers(self):
        """Multiplex.multigraph must exclude directed layers; multidigraph must only include directed layers."""
        self._write_file("m1/undir.tsv", "A\tB\n")
        self._write_file("m1/dir.tsv", "B\tC\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/undir.tsv, m1/dir.tsv]\n"
            "        graph_type: [00, 10]\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        multiplex = m.multiplexall_obj.multiplex_tuple[0]

        undir_edges = [(u, v, d["network_key"]) for u, v, d in multiplex.multigraph.edges(data=True)]
        dir_edges = [(u, v, d["network_key"]) for u, v, d in multiplex.multidigraph.edges(data=True)]

        self.assertEqual(len(undir_edges), 1)
        self.assertEqual(undir_edges[0][2], "m1/undir.tsv")
        self.assertEqual(dir_edges, [("B", "C", "m1/dir.tsv")])

    def test_bipartite_graph_and_digraph_separate_directed_edges(self):
        """BipartiteAll.graph must exclude directed bipartites; digraph must exclude undirected bipartites."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("m3/l1.tsv", "P\tQ\n")
        self._write_file("b12_undir.tsv", "A\tX\n")
        self._write_file("b23_dir.tsv", "X\tP\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "    m3:\n"
            "        layers: [m3/l1.tsv]\n"
            "bipartite:\n"
            "    b12_undir.tsv: {source: m1, target: m2, graph_type: 00}\n"
            "    b23_dir.tsv: {source: m2, target: m3, graph_type: 10}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        bip = m.bipartiteall_obj

        undir_edges = [(u, v, d["network_key"]) for u, v, d in bip.graph.edges(data=True)]
        dir_edges = [(u, v, d["network_key"]) for u, v, d in bip.digraph.edges(data=True)]

        self.assertEqual(len(undir_edges), 1)
        self.assertEqual(undir_edges[0][2], "b12_undir.tsv")
        self.assertEqual(dir_edges, [("X", "P", "b23_dir.tsv")])

    def test_to_sif_with_directed_multiplex_and_bipartite(self):
        """to_sif must export directed multiplex and bipartite edges without crashing or duplicating edges."""
        self._write_file("m1/undir.tsv", "A\tB\n")
        self._write_file("m1/dir.tsv", "B\tC\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12_dir.tsv", "C\tX\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/undir.tsv, m1/dir.tsv]\n"
            "        graph_type: [00, 10]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12_dir.tsv: {source: m1, target: m2, graph_type: 10}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        rwr_df = m.random_walk_rank()
        sif_path = os.path.join(self.wdir, "out", "directed.sif")
        m.to_sif(rwr_df, path=sif_path)

        sif_df = pandas.read_csv(sif_path, sep="\t", header=None, names=["node1", "rel", "node2"])
        rows = list(sif_df.itertuples(index=False, name=None))

        # Exactly 4 edges total (no duplicates across undirected/directed graphs)
        self.assertEqual(len(rows), 4)
        # Directed edges must appear exactly once with preserved orientation (source -> target)
        self.assertEqual(rows.count(("B", "m1/dir.tsv", "C")), 1)
        self.assertEqual(rows.count(("C", "b12_dir.tsv", "X")), 1)

    def test_zero_outdegree_with_zero_lambda_avoids_nan(self):
        """Zero-outdegree state connected only to zero-lambda bipartite targets must not produce NaNs."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "B\tX\n")
        self._write_file("seeds.txt", "B\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "lamb:\n"
            "    - [1.0, 0.5]\n"
            "    - [0.0, 0.5]\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "        graph_type: [10]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 00}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        tm = TransitionMatrix(
            m.multiplexall_obj,
            m.bipartiteall_obj.bipartite_matrix,
            m.lamb,
        ).transition_matrixcoo.toarray()

        self.assertFalse(numpy.isnan(tm).any())
        # Column 1 (sink B in m1) has lamb[1, 0] == 0 so it must be all zeros (not NaN)
        numpy.testing.assert_allclose(tm[:, 1], numpy.zeros(4), atol=1e-12)

        df = m.random_walk_rank()
        self.assertFalse(df["score"].isna().any())
        scores = df.set_index("node")["score"]
        self.assertAlmostEqual(scores["B"], 0.7, places=9)
        self.assertAlmostEqual(scores["X"], 0.0, places=9)

    def test_directed_weighted_and_two_way_bipartites(self):
        """Weighted (11) and two-way directed bipartites must preserve direction, weights, and SIF export."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        # m1 -> m2 weighted: A -> X (3.0), A -> Y (1.0)
        self._write_file("b12.tsv", "A\tX\t3.0\nA\tY\t1.0\n")
        # m2 -> m1 unweighted: Y -> B
        self._write_file("b21.tsv", "Y\tB\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "        graph_type: [00]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 11}\n"
            "    b21.tsv: {source: m2, target: m1, graph_type: 10}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        tm = TransitionMatrix(
            m.multiplexall_obj,
            m.bipartiteall_obj.bipartite_matrix,
            m.lamb,
        ).transition_matrixcoo.toarray()

        # Column stochastic everywhere (all nodes have intra-multiplex undirected edges)
        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(4), atol=1e-12)
        # From A (col 0): bipartite transitions go to X (row 2) and Y (row 3) in 3:1 ratio (total lamb=0.5)
        self.assertAlmostEqual(tm[2, 0], 0.5 * 0.75, places=12)
        self.assertAlmostEqual(tm[3, 0], 0.5 * 0.25, places=12)
        # From X (col 2): no m2 -> m1 edge from X
        self.assertAlmostEqual(tm[0, 2], 0.0, places=12)
        self.assertAlmostEqual(tm[1, 2], 0.0, places=12)
        # From Y (col 3): m2 -> m1 edge Y -> B (row 1) has weight lamb=0.5
        self.assertAlmostEqual(tm[1, 3], 0.5, places=12)

        rwr_df = m.random_walk_rank()
        self.assertAlmostEqual(rwr_df["score"].sum(), 1.0, places=9)
        sif_path = os.path.join(self.wdir, "out", "two_way_bip.sif")
        m.to_sif(rwr_df, path=sif_path)
        sif_df = pandas.read_csv(sif_path, sep="\t", header=None, names=["node1", "rel", "node2"])
        rows = list(sif_df.itertuples(index=False, name=None))
        self.assertEqual(rows.count(("A", "b12.tsv", "X")), 1)
        self.assertEqual(rows.count(("A", "b12.tsv", "Y")), 1)
        self.assertEqual(rows.count(("Y", "b21.tsv", "B")), 1)
        self.assertEqual(len(rows), 5)

    def test_directed_multilayer_delta_positive_sink_with_bipartite(self):
        """With L > 1 and delta > 0, a directed sink keeps inter-layer coupling (1 - lamb) and bipartite (lamb)."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m1/l2.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "B\tX\n")
        self._write_file("seeds.txt", "B\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv, m1/l2.tsv]\n"
            "        delta: 0.5\n"
            "        graph_type: [10, 00]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 00}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        tm = TransitionMatrix(
            m.multiplexall_obj,
            m.bipartiteall_obj.bipartite_matrix,
            m.lamb,
        ).transition_matrixcoo.toarray()

        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(6), atol=1e-12)
        # B@l1 (col 1): intra-layer out-degree is 0, inter-layer coupling to B@l2 (row 3) is delta=0.5,
        # bipartite link to X (row 4) has lamb[1, 0] = 1/3 -> inter-layer gets 2/3, bipartite gets 1/3.
        self.assertAlmostEqual(tm[0, 1], 0.0, places=12)
        self.assertAlmostEqual(tm[3, 1], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(tm[4, 1], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(m.random_walk_rank()["score"].sum(), 1.0, places=9)

    def test_to_sif_parallel_and_mutual_directed_edges_with_top_filter(self):
        """to_sif must preserve parallel directed edges across layers, mutual edges, and top-k filtering."""
        self._write_file("m1/d1.tsv", "A\tB\nB\tA\nC\tD\n")
        self._write_file("m1/d2.tsv", "A\tB\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/d1.tsv, m1/d2.tsv]\n"
            "        graph_type: [10, 10]\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        rwr_df = m.random_walk_rank()

        # Full export: both parallel A->B edges (d1, d2), mutual B->A (d1), and C->D (d1)
        sif_all = os.path.join(self.wdir, "out", "all.sif")
        m.to_sif(rwr_df, path=sif_all)
        rows_all = list(
            pandas.read_csv(sif_all, sep="\t", header=None).itertuples(index=False, name=None)
        )
        self.assertEqual(len(rows_all), 4)
        self.assertEqual(rows_all.count(("A", "m1/d1.tsv", "B")), 1)
        self.assertEqual(rows_all.count(("A", "m1/d2.tsv", "B")), 1)
        self.assertEqual(rows_all.count(("B", "m1/d1.tsv", "A")), 1)
        self.assertEqual(rows_all.count(("C", "m1/d1.tsv", "D")), 1)

        # Top-1 filter selects only seed A: C->D must be excluded, A->B (d1, d2) and B->A (d1) kept
        sif_top1 = os.path.join(self.wdir, "out", "top1.sif")
        m.to_sif(rwr_df, path=sif_top1, top=1)
        rows_top1 = list(
            pandas.read_csv(sif_top1, sep="\t", header=None).itertuples(index=False, name=None)
        )
        self.assertEqual(len(rows_top1), 3)
        self.assertNotIn(("C", "m1/d1.tsv", "D"), rows_top1)
        self.assertEqual(rows_top1.count(("A", "m1/d1.tsv", "B")), 1)
        self.assertEqual(rows_top1.count(("A", "m1/d2.tsv", "B")), 1)
        self.assertEqual(rows_top1.count(("B", "m1/d1.tsv", "A")), 1)


class TestEdgeDirectionOption(DirectedTestCase):
    """Tests for the ``edge_direction`` config parameter of directed multiplex layers.

    ``source_target`` (default): a line "X Y" of a directed layer file is the edge X -> Y.
    ``target_source`` (former convention, used before 18 December 2026): a line "X Y" is the edge Y -> X.
    """

    def _monoplex_cfg(self, name, seed, edge_direction=None):
        lines = "r: 0.7\n"
        if edge_direction is not None:
            lines += "edge_direction: {}\n".format(edge_direction)
        lines += (
            "multiplex:\n"
            "    m1:\n"
            "        layers:\n"
            "            - m1/l1.tsv\n"
            "        graph_type: [10]\n"
            "seed: {}\n".format(seed)
        )
        return self._write_file(name, lines)

    def _scores(self, cfg):
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        return m.random_walk_rank().set_index("node")["score"]

    def test_default_is_source_target(self):
        """Without edge_direction, the line "A B" is the edge A -> B."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("seeds_A.txt", "A\n")
        self._write_file("seeds_B.txt", "B\n")
        explicit = self._scores(self._monoplex_cfg("cfg_a.yml", "seeds_A.txt", "source_target"))
        default = self._scores(self._monoplex_cfg("cfg_a2.yml", "seeds_A.txt"))
        self.assertAlmostEqual(default["B"], 0.3 * 0.7, places=9)
        self.assertAlmostEqual(default["A"], 0.7, places=9)
        numpy.testing.assert_allclose(default.values, explicit.values, atol=1e-12)
        from_b = self._scores(self._monoplex_cfg("cfg_b.yml", "seeds_B.txt"))
        self.assertAlmostEqual(from_b["B"], 0.7, places=9)
        self.assertAlmostEqual(from_b["A"], 0.0, places=9)

    def test_target_source_reverses_the_edges(self):
        """With target_source, the line "A B" is the edge B -> A (former convention, used before 18 December 2026)."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("seeds_A.txt", "A\n")
        self._write_file("seeds_B.txt", "B\n")
        from_a = self._scores(self._monoplex_cfg("cfg_a.yml", "seeds_A.txt", "target_source"))
        self.assertAlmostEqual(from_a["A"], 0.7, places=9)
        self.assertAlmostEqual(from_a["B"], 0.0, places=9)
        from_b = self._scores(self._monoplex_cfg("cfg_b.yml", "seeds_B.txt", "target_source"))
        self.assertAlmostEqual(from_b["B"], 0.7, places=9)
        self.assertAlmostEqual(from_b["A"], 0.3 * 0.7, places=9)

    def test_target_source_weighted_branching(self):
        """Weighted directed layer in target_source mode: lines "B A 3" and "C A 1" are A -> B (3) and A -> C (1)."""
        self._write_file("m1/l1.tsv", "B\tA\t3.0\nC\tA\t1.0\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "edge_direction: target_source\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "        graph_type: [11]\n"
            "seed: seeds.txt\n",
        )
        df = self._scores(cfg)
        self.assertAlmostEqual(df["A"], 0.7, places=9)
        self.assertAlmostEqual(df["B"], 0.3 * 0.75 * 0.7, places=9)
        self.assertAlmostEqual(df["C"], 0.3 * 0.25 * 0.7, places=9)

    def test_invalid_edge_direction_is_rejected(self):
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("seeds.txt", "A\n")
        cfg = self._monoplex_cfg("cfg.yml", "seeds.txt", "wrong_value")
        with self.assertRaises(SystemExit):
            multixrank.Multixrank(config=cfg, wdir=self.wdir)

    def test_non_string_edge_direction_is_rejected_cleanly(self):
        """A non-text value (number, empty) must stop with the error message, not with a traceback."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("seeds.txt", "A\n")
        for value in ["1", "", "[source_target]"]:
            cfg = self._monoplex_cfg("cfg.yml", "seeds.txt", value)
            with self.assertRaises(SystemExit):
                multixrank.Multixrank(config=cfg, wdir=self.wdir)

    def test_both_conventions_give_identical_results_with_swapped_columns(self):
        """The same network written in both conventions (columns swapped) must give identical scores,
        and column-stochastic transition matrices, with bipartites, several layers and delta = 0."""
        edges = [("A", "B"), ("A", "C"), ("C", "D"), ("D", "B")]
        self._write_file("src_tgt/l1.tsv", "".join("{}\t{}\n".format(u, v) for u, v in edges))
        self._write_file("tgt_src/l1.tsv", "".join("{}\t{}\n".format(v, u) for u, v in edges))
        for d in ["src_tgt", "tgt_src"]:
            self._write_file(d + "/l2.tsv", "A\tD\nB\tC\n")  # undirected layer
        self._write_file("m2/l1.tsv", "X\tY\nY\tZ\n")
        self._write_file("b12.tsv", "A\tX\nB\tY\nD\tZ\n")
        self._write_file("seeds.txt", "B\n")
        results = []
        for d, direction in [("src_tgt", "source_target"), ("tgt_src", "target_source")]:
            cfg = self._write_file(
                "cfg_{}.yml".format(d),
                "r: 0.6\n"
                "edge_direction: {}\n"
                "multiplex:\n"
                "    m1:\n"
                "        layers: [{d}/l1.tsv, {d}/l2.tsv]\n"
                "        delta: 0\n"
                "        graph_type: [10, 00]\n"
                "    m2:\n"
                "        layers: [m2/l1.tsv]\n"
                "        graph_type: [00]\n"
                "bipartite:\n"
                "    b12.tsv: {{source: m1, target: m2, graph_type: 00}}\n"
                "seed: seeds.txt\n".format(direction, d=d),
            )
            m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
            tm = TransitionMatrix(
                m.multiplexall_obj, m.bipartiteall_obj.bipartite_matrix, m.lamb
            ).transition_matrixcoo.toarray()
            # D has no outgoing edge in layer 1 but is linked in layer 2, and the sink B is linked by the bipartite:
            # no state may lose probability, except none here (all states have some outgoing edge)
            numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(tm.shape[0]), atol=1e-12)
            results.append(m.random_walk_rank()["score"].values)
        numpy.testing.assert_allclose(results[0], results[1], atol=1e-12)
        self.assertAlmostEqual(results[0].sum(), 1.0, places=9)

    def test_target_source_monoplex_with_bipartite_is_column_stochastic(self):
        """Philipp's example (directed A -> B, undirected X - Y, bipartites A - X and B - Y) in target_source mode."""
        self._write_file("m1/l1.tsv", "B\tA\n")  # edge A -> B in target_source mode
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "A\tX\nB\tY\n")
        self._write_file("seeds.txt", "B\n")
        cfg = self._write_file(
            "cfg.yml",
            "r: 0.7\n"
            "edge_direction: target_source\n"
            "multiplex:\n"
            "    m1:\n"
            "        layers: [m1/l1.tsv]\n"
            "        graph_type: [10]\n"
            "    m2:\n"
            "        layers: [m2/l1.tsv]\n"
            "        graph_type: [00]\n"
            "bipartite:\n"
            "    b12.tsv: {source: m1, target: m2, graph_type: 00}\n"
            "seed: seeds.txt\n",
        )
        m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
        tm = TransitionMatrix(m.multiplexall_obj, m.bipartiteall_obj.bipartite_matrix, m.lamb).transition_matrixcoo.toarray()
        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(4), atol=1e-12)
        self.assertAlmostEqual(m.random_walk_rank()["score"].sum(), 1.0, places=9)

    def test_to_sif_writes_edges_in_the_direction_of_the_walk(self):
        """In both modes the SIF edge goes from the node where the walker leaves to the node where it arrives."""
        self._write_file("seeds.txt", "A\n")
        for direction, line in [("source_target", "A\tB\n"), ("target_source", "B\tA\n")]:
            self._write_file("m1/l1.tsv", line)
            cfg = self._write_file(
                "cfg_{}.yml".format(direction),
                "edge_direction: {}\n"
                "multiplex:\n"
                "    m1:\n"
                "        layers: [m1/l1.tsv]\n"
                "        graph_type: [10]\n"
                "seed: seeds.txt\n".format(direction),
            )
            m = multixrank.Multixrank(config=cfg, wdir=self.wdir)
            sif_path = os.path.join(self.wdir, "out", direction + ".sif")
            m.to_sif(m.random_walk_rank(), path=sif_path)
            rows = list(pandas.read_csv(sif_path, sep="\t", header=None).itertuples(index=False, name=None))
            self.assertEqual(rows, [("A", "m1/l1.tsv", "B")], direction)


if __name__ == "__main__":
    unittest.main()
