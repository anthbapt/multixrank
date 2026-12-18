import os
import tempfile
import unittest

import numpy
import pandas

import multixrank
from multixrank.TransitionMatrix import TransitionMatrix


class TestDirectedEdges(unittest.TestCase):
    """Tests for directed multiplex and bipartite edge handling (preserving 0.3.x column-to-row multiplex convention)."""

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

    def test_directed_monoplex_column_to_row_convention(self):
        """Under the 0.3.x destination-source convention, lines 'B A' and 'C A' propagate A -> B and A -> C."""
        self._write_file("m1/l1.tsv", "B\tA\nC\tA\n")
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

        # Nodes are sorted: [A, B, C]. Column 0 (source A) transitions to B (row 1) and C (row 2).
        expected_tm = numpy.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ]
        )
        numpy.testing.assert_allclose(tm, expected_tm, atol=1e-12)

        df_a = m_a.random_walk_rank().set_index("node")["score"]
        self.assertAlmostEqual(df_a["A"], 0.7, places=9)
        self.assertAlmostEqual(df_a["B"], 0.105, places=9)
        self.assertAlmostEqual(df_a["C"], 0.105, places=9)

        # Starting from sink B must NOT propagate back to A or C.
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

    def test_directed_weighted_multiplex_column_to_row_convention(self):
        """Directed weighted lines 'B A 3.0' and 'C A 1.0' split flow 3:1 from A to B and C."""
        self._write_file("m1/l1.tsv", "B\tA\t3.0\nC\tA\t1.0\n")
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

    def test_directed_multilayer_multiplex_is_column_stochastic(self):
        """Directed layer in a multi-layer multiplex stays column-stochastic under delta=0.5."""
        # Layer 1 (directed, col-to-row): 'B A' -> A transitions to B; Layer 2 (undirected): A - C
        self._write_file("m1/l1.tsv", "B\tA\n")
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

        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(6), atol=1e-12)
        self.assertGreater(tm[1, 0], 0.0)
        self.assertAlmostEqual(tm[0, 1], 0.0, places=12)

        df = m.random_walk_rank()
        self.assertAlmostEqual(df["score"].sum(), 1.0, places=9)
        l1_scores = df.loc[df["layer"] == "m1/l1.tsv"].set_index("node")["score"]
        self.assertGreater(l1_scores["B"], 0.0)

    def test_directed_monoplex_with_bipartite_is_column_stochastic(self):
        """Directed monoplex connected via bipartite must have unit column sums and total score 1."""
        # m1 (directed, col-to-row): 'A B' -> B transitions to A; A has no intra-multiplex outgoing edges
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

        # Column sums must all be 1.0 (previously [0.5, 1.5, 1.0, 1.0]).
        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(4), atol=1e-12)
        # A (col 0) has no outgoing edge in m1 -> full probability 1.0 onto bipartite neighbor X (row 2).
        self.assertAlmostEqual(tm[1, 0], 0.0, places=12)
        self.assertAlmostEqual(tm[2, 0], 1.0, places=12)
        # B (col 1) splits 0.5 to A (row 0) and 0.5 to bipartite neighbor Y (row 3).
        self.assertAlmostEqual(tm[0, 1], 0.5, places=12)
        self.assertAlmostEqual(tm[3, 1], 0.5, places=12)

        df = m.random_walk_rank()
        self.assertAlmostEqual(df["score"].sum(), 1.0, places=9)

    def test_directed_multilayer_delta_zero_with_bipartite_is_column_stochastic(self):
        """With L > 1 and delta = 0, a zero-outdegree state with bipartite links must still sum to 1."""
        # m1 (L=2, delta=0): layer 1 directed 'A B' (A has no intra-layer outgoing edges), layer 2 undirected A - B
        # m2 (undirected): X - Y
        # bipartite: A - X
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m1/l2.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "A\tX\n")
        self._write_file("seeds.txt", "A\n")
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

        # All 6 states (A@l1, B@l1, A@l2, B@l2, X, Y) have outgoing transitions, so every column sums to 1.
        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(6), atol=1e-12)
        df = m.random_walk_rank()
        self.assertAlmostEqual(df["score"].sum(), 1.0, places=9)

    def test_directed_multilayer_delta_positive_sink_with_bipartite(self):
        """With L > 1 and delta > 0, a directed sink keeps inter-layer coupling (1 - lamb) and bipartite (lamb)."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m1/l2.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "A\tX\n")
        self._write_file("seeds.txt", "A\n")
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
        # A@l1 (col 0): no intra-layer outgoing edge, inter-layer coupling to A@l2 (row 2) is delta=0.5,
        # bipartite link to X (row 4) has lamb[1, 0] = 1/3 -> inter-layer gets 2/3, bipartite gets 1/3.
        self.assertAlmostEqual(tm[1, 0], 0.0, places=12)
        self.assertAlmostEqual(tm[2, 0], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(tm[4, 0], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(m.random_walk_rank()["score"].sum(), 1.0, places=9)

    def test_zero_outdegree_with_zero_lambda_avoids_nan(self):
        """Zero-outdegree state connected only to zero-lambda bipartite targets must not produce NaNs."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "A\tX\n")
        self._write_file("seeds.txt", "A\n")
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
        # Column 0 (A in m1) has no intra-multiplex outgoing edge and lamb[1, 0] == 0 -> all zeros, not NaN.
        numpy.testing.assert_allclose(tm[:, 0], numpy.zeros(4), atol=1e-12)

        df = m.random_walk_rank()
        self.assertFalse(df["score"].isna().any())
        scores = df.set_index("node")["score"]
        self.assertAlmostEqual(scores["A"], 0.7, places=9)
        self.assertAlmostEqual(scores["X"], 0.0, places=9)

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

    def test_directed_weighted_and_two_way_bipartites(self):
        """Weighted (11) and two-way directed bipartites must preserve direction, weights, and SIF export."""
        self._write_file("m1/l1.tsv", "A\tB\n")
        self._write_file("m2/l1.tsv", "X\tY\n")
        self._write_file("b12.tsv", "A\tX\t3.0\nA\tY\t1.0\n")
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

        numpy.testing.assert_allclose(tm.sum(axis=0), numpy.ones(4), atol=1e-12)
        self.assertAlmostEqual(tm[2, 0], 0.5 * 0.75, places=12)
        self.assertAlmostEqual(tm[3, 0], 0.5 * 0.25, places=12)
        self.assertAlmostEqual(tm[0, 2], 0.0, places=12)
        self.assertAlmostEqual(tm[1, 2], 0.0, places=12)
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

        self.assertEqual(len(rows), 4)
        self.assertEqual(rows.count(("B", "m1/dir.tsv", "C")), 1)
        self.assertEqual(rows.count(("C", "b12_dir.tsv", "X")), 1)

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


if __name__ == "__main__":
    unittest.main()
