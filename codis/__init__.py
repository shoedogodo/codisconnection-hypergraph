"""codis: co-disconnection hypergraphs for replicable mapping of white matter hyperintensity effects."""
from .hypergraph import (zcol, residualize_global, codisconnection_matrix, build_hypergraph, incidence,
                         hyperedge_features, hgnn_operator, adjusted_rand_index)
from .maps import Cohort, prepare, tstats, phenotype_map, all_maps, replication, Replicator
from .protocol import choose_k, frozen_test, GRID
from .anatomy import groupings, region_names

__version__ = '1.0.0'
