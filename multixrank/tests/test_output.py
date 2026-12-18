import os
import unittest

import pandas

import multixrank
from multixrank.PathManager import PathManager


class TestOutput(unittest.TestCase):
    """Tests of the aggregation of the scores and of the return value of write_ranking"""

    def setUp(self):
        self.wdir = os.path.join(PathManager.get_package_path(), 'data_example', 'airport')
        config = os.path.join(self.wdir, 'config_minimal.yml')
        self.mx = multixrank.Multixrank(config=config, wdir=self.wdir)
        self.rwr = self.mx.random_walk_rank()

    def test_write_ranking_returns_ranking_without_path(self):
        """write_ranking(path=None) returns the ranking and writes nothing"""
        ranking = self.mx.write_ranking(self.rwr)
        self.assertIsInstance(ranking, pandas.DataFrame)
        self.assertEqual(['multiplex', 'node', 'score'], list(ranking.columns))
        self.assertTrue((ranking.score.diff().dropna() <= 0).all())  # sorted by decreasing score

    def test_aggregations(self):
        """all aggregations run, including 'sum' (NameError before 0.4.0)"""
        positive = self.rwr.loc[self.rwr.score > 0]
        for aggregation in ['gmean', 'hmean', 'mean', 'sum']:
            ranking = self.mx.write_ranking(self.rwr, aggregation=aggregation)
            self.assertGreater(len(ranking), 0, aggregation)
        expected = positive.groupby(['multiplex', 'node']).score.sum()
        ranking = self.mx.write_ranking(self.rwr, aggregation='sum').set_index(['multiplex', 'node']).score
        node = expected.index[0]
        self.assertAlmostEqual(expected[node], ranking[node], places=12)

    def test_gmean_is_geometric_mean(self):
        """gmean equals the product of the layer scores to the power 1/n"""
        positive = self.rwr.loc[self.rwr.score > 0]
        expected = positive.groupby(['multiplex', 'node']).score.apply(lambda s: s.prod() ** (1.0 / len(s)))
        ranking = self.mx.write_ranking(self.rwr, aggregation='gmean').set_index(['multiplex', 'node']).score
        for node in expected.index[:20]:
            self.assertAlmostEqual(expected[node], ranking[node], places=12)


class TestNodeNames(unittest.TestCase):
    """Node names such as NA or null must stay text in every input file"""

    def test_na_like_node_names_in_layers_bipartite_and_seed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as wdir:
            for rel, content in [("m1/l1.tsv", "NA\tB\nB\tC\n"), ("m2/l1.tsv", "null\tY\nY\tZ\n"),
                                 ("b12.tsv", "NA\tnull\nC\tZ\n"), ("seeds.txt", "NA\n")]:
                os.makedirs(os.path.dirname(os.path.join(wdir, rel)), exist_ok=True)
                with open(os.path.join(wdir, rel), "w") as fout:
                    fout.write(content)
            with open(os.path.join(wdir, "cfg.yml"), "w") as fout:
                fout.write("r: 0.5\nmultiplex:\n    m1:\n        layers: [m1/l1.tsv]\n        graph_type: [00]\n"
                           "    m2:\n        layers: [m2/l1.tsv]\n        graph_type: [00]\n"
                           "bipartite:\n    b12.tsv: {source: m1, target: m2, graph_type: 00}\nseed: seeds.txt\n")
            ranking = multixrank.Multixrank(config=os.path.join(wdir, "cfg.yml"), wdir=wdir).random_walk_rank()
            scores = ranking.groupby('node').score.sum()
            self.assertIn('NA', scores.index)
            self.assertIn('null', scores.index)
            self.assertFalse(ranking.node.isna().any())
            self.assertGreater(scores['null'], 0)  # reached through the bipartite edge NA - null
            self.assertAlmostEqual(ranking.score.sum(), 1.0, places=9)


if __name__ == '__main__':
    unittest.main()
