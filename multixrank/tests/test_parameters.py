import unittest

import numpy

from multixrank.Parameters import Parameters


class TestCheckLamb(unittest.TestCase):
    """Tests for the validation of the 'lamb' parameter.

    lamb[i, j] is the probability to jump from the multiplex j to the multiplex i (column-to-row convention,
    as for the transition matrix): each column must sum to 1.
    """

    def test_uniform_lamb_is_accepted(self):
        Parameters.check_lamb(numpy.array([["1/3"] * 3] * 3), 3)

    def test_column_stochastic_lamb_is_accepted(self):
        # Default lambda for multiplexes with 1 and 2 layers: columns sum to 1, rows do not
        Parameters.check_lamb(numpy.array([["1/3", "1/3"], ["2/3", "2/3"]]), 2)

    def test_non_column_stochastic_lamb_is_rejected(self):
        # Rows sum to 1, columns sum to 2/3 and 4/3
        with self.assertRaises(StopIteration):
            Parameters.check_lamb(numpy.array([["1/3", "2/3"], ["1/3", "2/3"]]), 2)

    def test_lamb_element_out_of_range_is_rejected(self):
        with self.assertRaises(StopIteration):
            Parameters.check_lamb(numpy.array([["2", "0"], ["-1", "1"]]), 2)


if __name__ == "__main__":
    unittest.main()
