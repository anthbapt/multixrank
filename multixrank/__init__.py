__version__ = "0.4.1"

"""
MultiXrank
========
Universal multilayer Exploration by Random Walk with Restart
See https://multixrank.readthedocs.com for complete documentation.
"""

from multixrank.TransitionMatrix import TransitionMatrix
from multixrank.ConfigParser import ConfigParser
from multixrank.PathManager import PathManager
from multixrank.logger_setup import logger
from multixrank.Output import Output
import pathlib
import shutil
import pandas
import numpy
import copy
import sys
import os




class Multixrank(object):
    """Main class to run the random walk with restart in universal multiplex networks"""


    def __init__(self, config: str, wdir: str, pr = None):
        """
        Constructs an object for the random walk with restart.

        Args:
            config (str): Path to the configuration file in YML format. Paths will be used relative to the wdir path variable below
            wdir (str): Path to the working directory that will be as starting point to the paths in the config file.
            pr (array-like): Optional personalised PageRank restart vector, used instead of the seed file. One non-negative weight per node, the nodes of
                the first multiplex first, then those of the second multiplex, etc., each in the order of ``multiplexall_obj.multiplex_tuple[i].nodes``.
                The weight of a node is divided equally between its layers. It is rescaled to sum to 1. A ValueError is raised if the length is wrong or
                if the weights are negative, not finite or all zero.
        """

        #######################################################################
        #
        # Read ConfigPath
        #
        #######################################################################

        config_parser_obj = ConfigParser(config=config, wdir=wdir)
        config_parser_obj.parse()
        self.pr = pr
        self.wdir = os.path.join(os.getcwd(), wdir)

        if not os.path.isdir(self.wdir):
            logger.error('This input config_path is NOT a directory: {}'.format(self.wdir))
            sys.exit(1)

        #######################################################################
        #
        # paramater object from config_parser and properties
        #
        #######################################################################
        parameter_obj = config_parser_obj.parameter_obj
        self.r = parameter_obj.r
        self.lamb = parameter_obj.lamb
        logger.debug("Parameter 'lambda' is equal to: {}".format(self.lamb))

        #######################################################################
        #
        # multiplexall object from config_parser and properties
        #
        #######################################################################

        multiplexall_obj = config_parser_obj.multiplexall_obj
        self.multiplexall_obj = multiplexall_obj

        #######################################################################
        #
        # bipartite object from config_parser and properties
        #
        #######################################################################

        self.bipartiteall_obj = config_parser_obj.bipartitelist_obj

        self.multiplex_layer_count_list = [len(multiplexone_obj.layer_tuple) for multiplexone_obj in multiplexall_obj.multiplex_tuple]

        self.multiplexall_node_list2d = [multiplexone_obj.nodes for multiplexone_obj in multiplexall_obj.multiplex_tuple]

        # self. N nb of nodes in each multiplex
        # self.N = list()
        self.multiplexall_node_count_list = [len(x) for x in self.multiplexall_node_list2d]

        #######################################################################
        #
        # seed object from config_parser and properties
        #
        #######################################################################
        if type(self.pr) == type(None):
            self.seed_obj = config_parser_obj.seed_obj
        else:
            pr = numpy.asarray(self.pr, dtype=float)
            node_count = sum(self.multiplexall_node_count_list)
            if pr.ndim != 1 or pr.shape[0] != node_count:
                raise ValueError("pr must be a vector with one value per node ({} nodes in the multiplexes), got shape {}".format(node_count, pr.shape))
            if not numpy.isfinite(pr).all() or (pr < 0).any() or pr.sum() <= 0:
                raise ValueError("pr must contain finite non-negative values with a positive sum")
            self.pr = pr
            N = copy.deepcopy(self.multiplexall_node_count_list)
            N.insert(0,0)
            L = self.multiplex_layer_count_list
            # states are ordered layer by layer ([n0@L1, ..., nN@L1, n0@L2, ...]): tile, not repeat
            temp = [numpy.tile((self.pr[numpy.sum(N[:i]):numpy.sum(N[:i+1])]/L[i-1]),L[i-1]) for i in range(1,len(L)+1)]
            self.pr = numpy.concatenate(temp)

    # 1.3.3 :
    def __random_walk_restart(self, prox_vector, transition_matrixcoo, r):
        """

        Function that realize the RWR and give back the steady probability distribution for
        each multiplex in a dataframe.

        self.results (list) : A list of ndarray. Each ndarray correspond to the probability distribution of the
            nodes of the multiplex.

        """
        rwr_result_lst = list()
        threshold = 1e-10
        residue = 1
        itera = 1
        prox_vector_norm = prox_vector / (sum(prox_vector))
        restart_vector = prox_vector_norm
        while residue >= threshold:
            old_prox_vector = prox_vector_norm
            prox_vector_norm = (1 - r) * (transition_matrixcoo.dot(prox_vector_norm)) + r * restart_vector
            residue = numpy.sqrt(sum((prox_vector_norm - old_prox_vector) ** 2))
            itera += 1
        for k in range(len(self.multiplex_layer_count_list)):
            start = sum(numpy.array(self.multiplexall_node_count_list[:k]) * numpy.array(self.multiplex_layer_count_list[:k]))
            end = start + self.multiplexall_node_count_list[k] * self.multiplex_layer_count_list[k]
            data = numpy.array(prox_vector_norm[start:end])
            rwr_result_lst.append(data)
        return rwr_result_lst

    ###########################################################################
    # 2 :Analysis func##############################tions
    ###########################################################################

    # 2.1 :
    ###########################################################################

    # 2.1.1 :
    def random_walk_rank(self) -> pandas.DataFrame:
        """
        Function that carries ous the full random walk with restart from a list of seeds.

        Returns :
                rwr_ranking_df (pandas.DataFrame) : A pandas Dataframe with columns: multiplex, node, layer, score
        """
        bipartite_matrix = self.bipartiteall_obj.bipartite_matrix
        transition_matrix_obj = TransitionMatrix(multiplex_all=self.multiplexall_obj, bipartite_matrix=bipartite_matrix, lamb=self.lamb)
        transition_matrixcoo = transition_matrix_obj.transition_matrixcoo

        # Get initial seed probability distribution
        if type(self.pr) == type(None):
            prox_vector, seed_score = self.seed_obj.get_seed_scores(transition=transition_matrixcoo)
        else:
            prox_vector = self.pr
        # Run RWR algorithm
        rwr_ranking_lst = self.__random_walk_restart(prox_vector, transition_matrixcoo, self.r)
        rwr_ranking_df = self.__random_walk_rank_lst_to_df(rwr_result_lst=rwr_ranking_lst)

        return rwr_ranking_df

    def write_ranking(self, random_walk_rank: pandas.DataFrame, path: str = None, top: int = None, aggregation: str = "gmean", degree: bool = False) -> pandas.DataFrame:
        """Writes the 'random walk results' to a subnetwork with the 'top' nodes as a SIF format (See Cytoscape documentation)

        Args:
            rwr_ranking_df (pandas.DataFrame) : A pandas Dataframe with columns: multiplex, node, layer, score, which is the output of the random_walk_rank function
            path (str): Path to the output directory. If None, no file is written
            top (int): Top nodes based on the random walk score to be included in the SIF file
            aggregation (str): One of "nomean", "gmean", "hmean", "mean", or "sum"

        Returns:
            pandas.DataFrame: the ranking that is written to the output files
        """

        if not (aggregation in ['nomean', 'gmean', 'hmean', 'mean', 'sum']):
            logger.error('Aggregation parameter must take one of these values: "nomean", "gmean", "hmean", "mean", or "sum". '
                         'Current value: {}'.format(aggregation))
            sys.exit(1)
        
        output_obj = Output(random_walk_rank, self.multiplexall_obj, top=top, top_type="layered", aggregation=aggregation)
        if path is not None:
            output_obj.to_tsv(outdir=path, degree=degree)

        return output_obj._df

    def to_sif(self, random_walk_rank: pandas.DataFrame, path: str, top: int = None, top_type: str = 'layered', aggregation: str = 'gmean'):
        """Writes the 'random walk results' to a subnetwork with the 'top' nodes as a SIF format (See Cytoscape documentation)

        Args:
            rwr_ranking_df (pandas.DataFrame) : A pandas Dataframe with columns: multiplex, node, layer, score, which is the output of the random_walk_rank function
            path (str): Path to the SIF file
            top (int): Top nodes based on the random walk score to be included in the SIF file
            top_type (str): "layered" (top nodes for each multiplex) or "all" (top nodes of any multiplex)
            aggregation (str): One of "nomean", "gmean", "hmean", "mean", or "sum"

        Directed edges are written from the node where the random walker leaves to the node where it arrives,
        whatever the value of the 'edge_direction' parameter of the configuration file.
        """

        if not (aggregation in ['nomean', 'gmean', 'hmean', 'mean', 'sum']):
            logger.error('Aggregation parameter must take one of these values: "nomean", "gmean", "hmean", "mean", or "sum". '
                         'Current value: {}'.format(aggregation))
            sys.exit(1)

        if not (top_type in ['layered', 'all']):
            logger.error('top_type parameter must take one of these values: "layered" or "all". '
                         'Current value: {}'.format(top_type))
            sys.exit(1)
        
        output_obj = Output(random_walk_rank, self.multiplexall_obj, top=top, top_type=top_type, aggregation=aggregation)
        pathlib.Path(os.path.dirname(path)).mkdir(exist_ok=True, parents=True)
        output_obj.to_sif(path=path, bipartiteall=self.bipartiteall_obj)

    def __random_walk_rank_lst_to_df(self, rwr_result_lst) -> pandas.DataFrame:
        rwrrestart_df = pandas.DataFrame({'multiplex': [], 'node': [], 'layer': [], 'score': []})
        for i, multiplex in enumerate(self.multiplexall_obj.multiplex_tuple):
            multiplex_label_lst = [multiplex.key] * len(multiplex.nodes) * len(
                multiplex.layer_tuple)
            nodes = [item for subl in [multiplex.nodes] * len(multiplex.layer_tuple) for item in
                     subl]
            layer_lst = [item for subl in
                         [[layer.key] * len(multiplex.nodes) for layer in multiplex.layer_tuple] for
                         item in subl]
            if type(self.pr) == type(None):
                score = list(rwr_result_lst[i].T[0])
            else:
                score = list(rwr_result_lst[i].T)
            rwrrestart_df = pandas.concat([rwrrestart_df, pandas.DataFrame(
                {'multiplex': multiplex_label_lst, 'node': nodes, 'layer': layer_lst, 'score': score})], axis=0)
        return rwrrestart_df


class Example:

    def __init__(self):
        """Initiates example class"""
        self.package_path = PathManager.get_package_path()
        self.airport_input_path = os.path.join(self.package_path, 'data_example', 'airport')

    def write(self, path):
        """Writes file tree of working example to 'path' directory

        Args:
            path (str): Path to the output directory
        """
        try:
            shutil.copytree(self.airport_input_path, path)
        except FileExistsError:
            logger.error('Directory exists: {}'.format(path))

