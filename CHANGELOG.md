# Changelog

All notable changes to MultiXrank are documented in this file.

---

## [0.4.1] - 2026-12-18

Version 0.4.0 was tagged on GitHub but was **not published on PyPI**: its changes (see below) are released on PyPI in this version, together with the fixes listed here. Users of PyPI go directly from 0.3 to 0.4.1.

* MAINT Removed the deprecation warnings of recent SciPy and pandas versions (`scipy.sparse.diags` with an integer input, `scipy.sparse.csr` namespace, in-place sorting of the ranking). The results are identical.
* BUG Fixed the restart vector of the personalised PageRank (`pr` argument of `Multixrank`) for multiplexes with several layers: the node weights were expanded with `numpy.repeat` although the states are ordered layer by layer, so a non-uniform `pr` put its weights on the wrong nodes (for example `pr = [1, 0, 0]` on 2 layers gave `[.5, .5, 0, 0, 0, 0]` instead of `[.5, 0, 0, .5, 0, 0]`). A uniform `pr` and the seed-file strategy were not affected. The bug was already present in the former releases, including 0.3. Reported and fixed by Philipp ([@phfr](https://github.com/phfr)), pull request [#14](https://github.com/anthbapt/multixrank/pull/14), together with unit tests.
* BUG `pr` is now validated and documented: a list is accepted, and a vector of the wrong length (which was silently truncated, or raised a cryptic shape error), with negative or non-finite values, or with all zeros (which gave `NaN` scores) raises a clear `ValueError`.

---

## [0.4.0] - 2026-12-18 (GitHub only, released on PyPI in 0.4.1)

This version contains the changes of 18 December 2026. The number 0.3 had already been published on PyPI with the former code, so these changes are released as 0.4.0. They are referred to below as "this update", and "the former releases" are all the releases before 18 December 2026 (including 0.3).

This update fixes bugs in the handling of directed networks (transition matrix normalisation, graph construction and SIF export), changes the default order of the columns of directed multiplex layer files, and adds the `edge_direction` parameter to keep the former order.

## Acknowledgements

**Thank you to all the users of MultiXrank** for using the package, for their feedback and for their support.

Special thanks to the contributors who sent a pull request:

* **Philipp** ([@phfr](https://github.com/phfr), menchelab), pull request [#13](https://github.com/anthbapt/multixrank/pull/13): careful testing of directed networks, detailed report and fixes for the transition matrix normalisation, the separation of directed and undirected graphs and the SIF export, together with unit tests. All of these fixes are included in this release (items 2 to 5). The release differs from his pull request only in the edge convention (see the breaking change below).
* **Rémi Trimbour** ([@r-trimbour](https://github.com/r-trimbour)), pull request [#7](https://github.com/anthbapt/multixrank/pull/7): pointed out the inconsistency between the check and the documentation of the `lamb` parameter (item 6).
* **Corentin Drezen** ([@cdrezen](https://github.com/cdrezen)), pull request [#12](https://github.com/anthbapt/multixrank/pull/12): performance optimisations, ported into this release (item 10).
* **galadrielbriere** ([@galadrielbriere](https://github.com/galadrielbriere)), pull request [#6](https://github.com/anthbapt/multixrank/pull/6): the `aggregation` option of the output (`nomean`, `gmean`, `hmean`, `mean`, `sum`).

Thanks also to Nicolas Thierry-Mieg, Jedrzej Kubica and Sebastien Dejean for their feedback on directed networks and for the discussion on the edge convention.

### Breaking change: default order of the columns in directed layer files

| | Former releases | This update (default) |
|---|---|---|
| Line `X Y` of a directed multiplex layer file | edge `Y -> X` ("destination source") | edge `X -> Y` ("source destination") |

The new default is the order used by the Cytoscape SIF format and by `networkx.add_edge(u, v)`, so that files and `to_sif` outputs can be used directly with these tools.

**If you have directed multiplex layers written for the former releases**, add this line to your configuration file to get the same results as before:

```yaml
edge_direction: target_source
```

Without it, the directed layers are read in the opposite direction, and a warning is logged. This only concerns directed multiplex layers (graph type `10` or `11`):

* undirected networks (graph type `00` or `01`) are not affected;
* the files of directed bipartites are not affected: a line `X Y` is always the edge from `X`, a node of the multiplex given as `source` in the configuration file, to `Y`, a node of the multiplex given as `target`.

### Mathematical context

MultiXrank implements Random Walk with Restart (RWR) on universal multilayer networks (Baptista, Gonzalez & Baudot, *Communications Physics* 5, 170, 2022; DOI: `10.1038/s42005-022-00937-9`):

$$\mathbf{p}^{(t+1)} = (1 - r)\tilde{S}\mathbf{p}^{(t)} + r\mathbf{p}^{(0)}$$

The transition matrix $\tilde{S}$ follows the column-to-row convention with column normalisation: column $j$ holds the probabilities of moving from state $j$ to the other states, so every non-dangling column must sum to 1. This is unchanged. The `edge_direction` parameter only sets how the edges of the layer files are read.

### Summary of changes

| # | Area | Summary | Severity |
|---|---|---|---|
| 1 | Configuration | New `edge_direction` parameter (`source_target` by default, or `target_source`) | **Breaking change** |
| 2 | Transition matrix | Fix non-stochastic columns for directed layers combined with bipartites | **High (scientific)** |
| 3 | Transition matrix | Fix probability leakage (and `0/0` `NaN` guard) for states without intra-multiplex flow when `L > 1` and `delta = 0` | **High (scientific)** |
| 4 | Graph construction | Separate undirected and directed graphs in `Multiplex` and `BipartiteAll` | Medium (export/API) |
| 5 | SIF export | Fix `KeyError` crash in `Output.to_sif` on directed multiplex edges | Medium (crash) |
| 6 | Parameters | Clarify the `lamb` convention (each column sums to 1) in the documentation and in the error message of `check_lamb` | Documentation / message |
| 7 | Documentation | Document the direction of the edges in the network files | Documentation |
| 8 | Test suite | Add 25 unit tests (20 on directed edges and the `edge_direction` parameter, 1 on the airport example, 4 on `check_lamb`) | Tests |

> **Impact on existing results:** undirected networks are not affected. Directed multiplex layers need `edge_direction: target_source` to reproduce the results of the former releases (see above). The rankings of the directed airport example with `edge_direction: target_source` are identical to those of the former releases.

---

### Added

#### 1. `edge_direction` parameter (`multixrank/ConfigParser.py`, `multixrank/MultiplexLayer.py`)

* `edge_direction: source_target` (default): the first column of a directed multiplex layer file is the source of the edge.
* `edge_direction: target_source`: the first column is the target of the edge (former convention, used by all the releases before 18 December 2026).
* Any other value stops MultiXrank with an error. A warning is logged when a directed layer is read and the parameter is not set.
* The parameter is applied when the layer is read: the transition matrix, the random walk and the exports are the same in both modes. In both modes, `to_sif` writes the directed edges from the node where the random walker leaves to the node where it arrives.

---

### Fixed

#### 2. Non-stochastic transition matrix for directed layers combined with bipartites (`multixrank/TransitionMatrix.py`)

* **What was wrong:** `get_normalisation_alpha_alpha` normalised the intra-multiplex block with the untransposed supra-adjacency matrix, while `get_normalization_bipartite_alpha_beta` read the transposed matrix (`multiplex_all.supra_adj_matrix_list`) to find the states without intra-multiplex flow. For directed layers the two matrices differ, so the intra-multiplex and bipartite weights of a state could both be applied, or neither, and the columns of the transition matrix no longer summed to 1.
* **Example** (former releases; directed layer with the line `A B`, undirected layer `X - Y`, bipartite `A - X` and `B - Y`, seed `B`): column sums `[0.5, 1.5, 1.0, 1.0]` and sum of the RWR scores `1.1320625`. With this update, the column sums are all `1.0` and the sum of the RWR scores is `1.0`.
* **Fix:** both normalisations now use the same supra-adjacency matrices (`self.multiplex_all.supra_adj_matrix_list`).

#### 3. Probability leakage and `0/0` `NaN` when `L > 1` and `delta = 0` (`multixrank/TransitionMatrix.py`)

* **What was wrong:**
  1. The rescaling of the bipartite weights was only applied if the multiplex had a single layer (`self_L[beta] == 1`). With several layers and `delta = 0`, a state without intra-multiplex flow (for example a directed sink) kept only part of its probability. In a test case, its column summed to `0.3333` and the sum of the RWR scores was `0.8978`.
  2. If a state without intra-multiplex flow was linked only to multiplexes with `lamb = 0`, the normalisation divided `0` by `0` and produced `NaN`.
* **Fix:** the condition is now `if adjacency[k] == 0:`. For `delta > 0` the inter-layer coupling guarantees `adjacency[k] > 0`, so the behaviour for `delta > 0` is unchanged. An `elif norm == 0: diago_down[k] = 0` branch avoids the `NaN`.

#### 4. Directed and undirected graphs mixed in `Multiplex` and `BipartiteAll` (`multixrank/Multiplex.py`, `multixrank/BipartiteAll.py`)

* **What was wrong:** `networkx.DiGraph` is a subclass of `networkx.Graph`, so `isinstance(G, networkx.Graph)` is also true for directed graphs. As a result:
  * directed layers were added to the undirected `Multiplex.multigraph` as well as to `multidigraph`;
  * directed bipartites were added to `BipartiteAll.graph`, and undirected bipartites were added to `BipartiteAll.digraph`, so that `to_sif` wrote every undirected bipartite edge twice.
* **Fix:** the three tests now use `is_directed()`:
  * `Multiplex.multigraph`: `if not layer.networkx.is_directed():`
  * `BipartiteAll.graph`: `if not bipartite_obj.networkx.is_directed():`
  * `BipartiteAll.digraph`: `if bipartite_obj.networkx.is_directed():`

#### 5. `Output.to_sif` crash on directed multiplex edges (`multixrank/Output.py`)

* **What was wrong:** the loop over the directed multiplex edges queried `multigraph` instead of `multidigraph` and did not pass the edge index, so `get_edge_data(u, v)` returned a dictionary keyed by edge index and `to_sif` failed with `KeyError: 'network_key'` for any directed multiplex layer.
* **Fix:** the loop now reads `self.multiplexall.multidigraph.get_edge_data(u, v, edgeidx)`, as the loop over the undirected edges does.

#### 6. Convention of the `lamb` parameter (`multixrank/Parameters.py`, documentation) — thanks to Rémi Trimbour (@r-trimbour, PR #7)

* **What was inconsistent:** `lamb[i, j]` is the probability to jump from the multiplex `j` to the multiplex `i`, and the transition matrix (column-normalised) requires each **column** of `lamb` to sum to 1. This is what `check_lamb` checks, and the default `lamb` computed by `ParameterLambda` has columns summing to 1 (but not rows, when the multiplexes have different numbers of layers). However, the error message of `check_lamb` mentioned `sum(lamb[k,:])` (a row), and the documentation described `lambda_ij` as the jump from `i` to `j`.
* **Change:** the error message now states that each column must sum to 1 and what `lamb[i,j]` means, and the documentation (`reference.rst` and the comment of `config_full.yml`) gives the column-to-row convention. The check itself is unchanged: the row check proposed in PR #7 would reject the default `lamb` of `ParameterLambda` (for example for multiplexes with 1 and 2 layers) and would accept matrices that the transition matrix does not honour, unless the convention of `lamb` was changed everywhere, which would change the meaning of existing configuration files.

#### 9. `aggregation="sum"` crashed (`multixrank/Output.py`)

* **Bug:** `np.sum` was used without importing `numpy`, so `write_ranking(..., aggregation="sum")` and `to_sif(..., aggregation="sum")` raised `NameError`. Found while reviewing PR #12 (Corentin Drezen).
* **Fix:** `numpy` is imported.

#### 10b. Node names such as `NA` or `null` (`multixrank/Bipartite.py`, `multixrank/Seed.py`)

* **Bug:** the bipartite and seed files were read without `keep_default_na=False` (the layer files already had it), so a node called `NA`, `null`, `None` or `nan` became a missing value and was silently lost or mis-linked.
* **Fix:** the names are kept as text in all the input files. The `edge_direction` value is also read as text, so a non-text value (for example `edge_direction: 1`) now stops with the error message instead of a traceback.

---

### Changed

#### 10. Performance optimisations — thanks to Corentin Drezen (@cdrezen, PR #12)

The pull request proposed several speed-ups. Only the ones that do not change the results were kept, re-written on top of the corrected code of this release (the pull request as a whole could not be merged: it is based on the code before the corrections above, and duplicated the code paths with `_old` variants). The outputs (rankings with all aggregations, and SIF files) of the airport examples are identical before and after.

* `MultiplexLayer.networkx` and `Bipartite.networkx`: the edges are added in one call from arrays instead of `networkx.from_pandas_edgelist`.
* `MultiplexAll.multigraph`: the multiplex graphs are composed in one pass (`networkx.compose_all`).
* `TransitionMatrix.get_normalisation_alpha_alpha`: the column sums of the bipartite matrices (`sum(diago)`) are computed once, not for each node.
* `Output`: the geometric mean is computed as `exp(mean(log(score)))`, and the nodes selected for the SIF export are kept in a `set`.
* `Multixrank.write_ranking` returns the ranking as a `pandas.DataFrame`, and `path` is optional (nothing is written if `path=None`).

#### 11. Supported Python versions (`setup.py`, `.github/workflows/run-tests.yml`)

* Python 3.8 and 3.9 (end of life) are no longer supported or tested. `setup.py` now requires Python 3.10 or later and lists the classifiers 3.10 to 3.15.
* The continuous integration runs the tests on Python 3.10 to 3.15 with pip (the matrix version is the one that runs the tests), also on pull requests.

---

### Documentation

* `doc/content/reference.rst`: description of the convention of `lambda`, and new section "Direction of the edges in the network files" and description of the `edge_direction` parameter.

### Tests and snapshots

* **Added `multixrank/tests/test_directed.py`** (21 unit tests with analytical expected values):
  * forward propagation and blocking of backward propagation in directed unweighted and weighted layers, and in a directed layer of a multi-layer multiplex;
  * column-stochasticity of directed layers combined with bipartites, with `delta = 0` and `delta > 0`;
  * the `norm == 0` guard when a state is linked only to bipartites with `lamb = 0`;
  * one-way, weighted and two-way directed bipartites;
  * the separation of `Multiplex.multigraph`/`multidigraph` and `BipartiteAll.graph`/`digraph`;
  * `Output.to_sif` with directed multiplex and bipartite edges, parallel and mutual directed edges, and the `top` filter;
  * the `edge_direction` parameter: default value, reversed edges with `target_source`, weighted layers, invalid value, identical scores for the same network written in both conventions with swapped columns, and `to_sif` in both modes.
* **Added `multixrank/tests/test_output.py`** (4 tests): `write_ranking` return value and optional `path`, all aggregations including `sum`, `gmean` against the product formula, and node names such as `NA` and `null` in layers, bipartites and seeds.
* **Added `multixrank/tests/test_parameters.py`** (4 unit tests of `check_lamb`): uniform and column-stochastic `lamb` accepted, `lamb` with rows but not columns summing to 1 rejected, out-of-range element rejected.
* **Added `test_airport_minimal_directed_target_source`** (`test_airport.py`, with `config_minimal_directed_target_source.yml`): with `edge_direction: target_source`, the rankings of the directed airport example are identical to those of the former releases (reference outputs kept in `outdir_bak/ranking_default_directed*_target_source`).
* **Updated snapshots:**
  * `outdir_bak/ranking_default_directed*`: rankings of the directed airport example with the new default (`source_target`).
  * `outdir_bak/ranking_default_top3.sif`: `config_minimal.yml` has only undirected bipartites, which were written twice in the 237-line snapshot. The 70 duplicated lines were removed (167 lines remain, identical to the first 167 lines of the previous file).

### Verification

```bash
python3 -m unittest discover -s multixrank/tests -v
```

54 tests, all passing: 24 existing tests, 1 new airport test, 21 new directed-edge tests, 4 new `check_lamb` tests and 4 new output tests.
