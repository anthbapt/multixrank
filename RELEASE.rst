**Changes In Version 0.4.1 (Dec 18, 2026)**

- Version 0.4.0 was tagged on GitHub but not published on PyPI: its changes (below) are released on PyPI in this version. Users of PyPI go directly from 0.3 to 0.4.1
- MAINT Removed the deprecation warnings of recent SciPy and pandas versions. The results are identical
- BUG Fixed the restart vector of the personalised PageRank (``pr`` argument) for multiplexes with several layers: a non-uniform ``pr`` put its weights on the wrong nodes (``numpy.repeat`` instead of ``numpy.tile``). A uniform ``pr`` and the seed-file strategy were not affected. The bug was present in the former releases, including 0.3. Reported and fixed by Philipp (@phfr), PR #14
- BUG ``pr`` is now validated and documented: a list is accepted, and a vector of the wrong length, with negative or non-finite values, or with all zeros (which gave ``NaN`` scores) raises a clear ``ValueError``

**Changes In Version 0.4.0 (Dec 18, 2026, GitHub only)**

- **BREAKING CHANGE** The default order of the columns in the files of directed multiplex layers is now ``source target``: a line ``X Y`` is the edge ``X -> Y``, as in the Cytoscape SIF format and networkx. Before this update, it was read as ``Y -> X``. To run a directed network written for the earlier releases, add ``edge_direction: target_source`` to the config file. A warning is logged when a directed layer is read without this parameter. Undirected networks and bipartite files are not affected
- NEW ``edge_direction`` config parameter (``source_target`` or ``target_source``) and documentation of the direction of the edges in the network files
- BUG Fixed non-stochastic transition matrices (columns summing to more or less than 1, and RWR scores not summing to 1) for directed multiplex layers combined with bipartites: the intra-multiplex and bipartite normalisations now use the same supra-adjacency matrix (``TransitionMatrix``)
- BUG Fixed probability leakage for states without intra-multiplex flow in multiplexes with several layers and ``delta = 0``, and guarded against ``0/0`` ``NaN`` when the connected bipartite targets have ``lamb = 0``
- BUG Separated directed and undirected graphs in ``Multiplex.multigraph``, ``BipartiteAll.graph`` and ``BipartiteAll.digraph`` (this duplicated the undirected bipartite edges in the SIF output)
- BUG Fixed ``Output.to_sif`` crash (``KeyError`` / ``TypeError``) on directed multiplex edges
- CI The tests now run on Python 3.10 to 3.15. Python 3.8 and 3.9 (end of life) are no longer supported or tested: ``setup.py`` requires Python 3.10 or later
- BUG Node names such as ``NA`` or ``null`` are now kept as text in the bipartite and seed files (they were read as missing values)
- PERF Faster loading and output, ported from the optimisations proposed by Corentin Drezen (PR #12): edges of the layers and bipartites are added in one call from arrays, ``MultiplexAll.multigraph`` is built in one pass, the row sums of the bipartite matrices are computed once in ``TransitionMatrix`` and the geometric mean of the scores is computed with logarithms. The results are identical
- BUG Fixed ``NameError`` with ``aggregation="sum"`` (missing ``numpy`` import in ``Output``)
- NEW ``Multixrank.write_ranking`` returns the ranking, and ``path`` is optional (nothing is written when ``path`` is ``None``)
- TST Added directed-edge unit tests in ``multixrank/tests/test_directed.py``, and updated the SIF and directed airport snapshots
- DOC Clarified the convention of ``lamb`` (``lamb[i,j]`` is the jump from the multiplex ``j`` to the multiplex ``i``; each column sums to 1) in the documentation and in the error message of ``check_lamb``
- Thanks to all the users of MultiXrank for their support and feedback, and in particular to the contributors of pull requests: Philipp (GitHub: phfr, PR #13) for the directed-edge fixes, Rémi Trimbour (r-trimbour, PR #7) for pointing out the inconsistency in ``check_lamb``, Corentin Drezen (cdrezen, PR #12) for the performance optimisations, and galadrielbriere (GitHub, PR #6) for the ``aggregation`` option of the output. Thanks also to Nicolas Thierry-Mieg, Jedrzej Kubica and Sebastien Dejean for the discussion on the edge convention

**Changes In Version 0.2 (Jul 11, 2023)**

- works with latest version of scipy (v.1.11.1)
- works with latest version of networkx (v.3.1)
- support different mean for the aggregation of scores across the different layers of each multiplex network
	* 'gmean': geometric mean, use by default and the only defined for multiXrank < v.0.2
	* 'mean': arithmetic mean
	* 'hmean': harmonic mean
    	* 'sum': sum of nodes score through each layer
	* 'nomean': output scores of every layers without mean
- support personalised pagerank and pagerank methods

**Changes In Version 0.1 (May 16, 2022)**

- BUG Fixed test lambda parameter
- BUG directed networks fixed

**Changes In Version 0.0.8 (Jul 9, 2021)**

- BUG Fixed default parameters and lambda parameter for one-multiplex-only system
- TST Added tests

**Changes In Version 0.0.7 (Jul 8, 2021)**

- BUG fixed get_normalization_bipartite_alpha_beta
- TST Added biological and hetionet tests

**Changes In Version 0.0.6 (Jun 26, 2021)**

- ENH Print error and exit if multiplex or bipartite emp

**Changes In Version 0.0.5 (Jun 26, 2021)**

- BUG fixed BipartiteAll matrix

**Changes In Version 0.0.4 (Jun 24, 2021)**

- BUG Fixed self_loops parameter

**Changes In Version 0.0.3 (Jun 22, 2021)**

- BUG Fixed weighted networks bug
- ENH Added Boolean self_loops parameter to keep or not self-loops
- RFR TSV output gives one file per multiplex
- RFR Boolean codes with first digit=directed, second digit=weighted: 00, 01, 10, 11.
- BUG Fixed transition matrix

**Changes In Version 0.0.2 (Mai 7, 2021)**

- DOC Large documentation changes
- ENH File and parameter inputs defined in YAML config file
- RFR Large refactoring of the code into different classes
- TST More tests

**Changes In Version 0.0.1 (April 1, 2021)**

- Original code of Anthony Baptista reformatted for a python package

