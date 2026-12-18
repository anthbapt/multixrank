import os
import tempfile
import unittest

import numpy

import multixrank


def _write_network(wdir, files, config):
    for rel, content in files.items():
        os.makedirs(os.path.dirname(os.path.join(wdir, rel)) or wdir, exist_ok=True)
        with open(os.path.join(wdir, rel), "w") as fout:
            fout.write(content)
    config_path = os.path.join(wdir, "config.yml")
    with open(config_path, "w") as fout:
        fout.write(config)
    return config_path


class TestPersonalisedPageRank(unittest.TestCase):
    """The pr vector (one value per node) must be expanded to every layer of the node.

    The states of a multiplex are ordered layer by layer ([A@l1, B@l1, ..., A@l2, B@l2, ...]),
    so the vector must be tiled (numpy.tile), not repeated element-wise (numpy.repeat).
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wdir = self.tmpdir.name
        files = {"l1.tsv": "A\tB\nB\tC\nC\tD\n", "l2.tsv": "A\tC\nB\tD\n", "l3.tsv": "A\tD\nB\tC\n", "seeds.txt": "A\n"}
        self.config = _write_network(self.wdir, files, "multiplex:\n    m1:\n        layers: [l1.tsv, l2.tsv, l3.tsv]\n"
                                                       "        graph_type: [00, 00, 00]\nseed: seeds.txt\n")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_non_uniform_pr(self):
        """each node keeps its own weight in every layer"""
        pr = numpy.array([0.1, 0.2, 0.3, 0.4])
        mx = multixrank.Multixrank(config=self.config, wdir=self.wdir, pr=pr)
        numpy.testing.assert_allclose(mx.pr, numpy.tile(pr / 3, 3))

    def test_pr_on_one_node_equals_seed_on_this_node(self):
        """a pr vector concentrated on node A gives the same ranking as the seed A"""
        seed_rwr = multixrank.Multixrank(config=self.config, wdir=self.wdir).random_walk_rank()
        pr_rwr = multixrank.Multixrank(config=self.config, wdir=self.wdir,
                                       pr=numpy.array([1.0, 0.0, 0.0, 0.0])).random_walk_rank()
        seed_scores = seed_rwr.set_index(['layer', 'node']).score.sort_index()
        pr_scores = pr_rwr.set_index(['layer', 'node']).score.sort_index()
        numpy.testing.assert_allclose(pr_scores.values, seed_scores.values, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
