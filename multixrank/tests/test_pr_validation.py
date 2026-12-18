import os
import unittest

import numpy

import multixrank
from multixrank.PathManager import PathManager


class TestPrValidation(unittest.TestCase):
    """The pr vector is checked when the Multixrank object is created (airport example: 69 nodes)"""

    def setUp(self):
        self.wdir = os.path.join(PathManager.get_package_path(), 'data_example', 'airport')
        self.config = os.path.join(self.wdir, 'config_minimal.yml')

    def _mx(self, pr):
        return multixrank.Multixrank(config=self.config, wdir=self.wdir, pr=pr)

    def test_list_is_accepted(self):
        pr = [0.0] * 68 + [1.0]
        numpy.testing.assert_allclose(self._mx(pr).pr, self._mx(numpy.array(pr)).pr)

    def test_wrong_length(self):
        for pr in (numpy.ones(10), numpy.ones(80), numpy.ones((69, 2))):
            with self.assertRaises(ValueError):
                self._mx(pr)

    def test_invalid_values(self):
        for pr in (numpy.zeros(69), -numpy.ones(69), numpy.full(69, numpy.nan), numpy.full(69, numpy.inf)):
            with self.assertRaises(ValueError):
                self._mx(pr)


if __name__ == '__main__':
    unittest.main()
