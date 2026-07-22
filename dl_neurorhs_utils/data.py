import os

from neurorhs.preprocessing.preprocess import process_params, collapse_nodes
import networkx as nx
import pandas as pd

def to_point(g, metadata):
    mappingN = pd.Series(
    metadata.loc[metadata['type'] == 'root', 'node_id'].values,
    index=metadata.loc[metadata['type'] == 'root', 'neuron_id'].values
    ).to_dict()

    mapping = {}
    for node, data in g.nodes(data=True):
        node_type = data.get('type')
        if node_type != 'connector':
            neuron_id = int(data.get('owner').split('.')[0])
            mapping[node] = str(mappingN[neuron_id])


    # 3. Collapse the nodes
    collapsed_g = collapse_nodes(g, mapping)

    # Set type="root" for all the new morphology nodes
    for node in list(collapsed_g.nodes()):
        node_type = collapsed_g.nodes[node].get('type')
        if node_type != 'connector':
            assert collapsed_g.nodes[node]['type'] == 'root'

    return collapsed_g

import gdown
import os
from neurorhs.io import load_context

__CACHEDIR = '.cache'
def get_by_link(output_name, url, read_foo):
    global __CACHEDIR
    if not os.path.exists(__CACHEDIR):
        os.makedirs(__CACHEDIR)
    if os.path.exists(lp:=os.path.join(__CACHEDIR, output_name)):
        return read_foo(lp)
    gdown.download(url, lp, quiet=False)
    return get_by_link(output_name, url, read_foo)

def get_3kpoints():
    url = 'https://drive.google.com/file/d/1y7XUWBYyIFUyNqgpaqJTPsthhYtRwta4/view?usp=drive_link'
    return get_by_link("3k_points.jconn", url, load_context)

def get_3k_full():
    url = 'https://drive.google.com/file/d/1oKgFFZ-P7YjznMeJuIBe_luon72UD7Lz/view?usp=drive_link'
    return get_by_link("3k_full.jconn", url, load_context)
