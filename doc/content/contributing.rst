Contributor Guide
=================

The docstring format is 'Google'.
Examples are given here: https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html

Running the tests
-----------------

From the root of the repository:

.. code-block:: bash

    python -m unittest discover -v

The tests are also run by the continuous integration (GitHub Actions) on Python 3.10 to 3.15 for each push and pull request.
When a change modifies the expected rankings, explain why in the pull request and in ``RELEASE.rst``.
