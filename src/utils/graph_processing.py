import networkx as nx

from src.utils.louvain_capped import louvain_communities_capped

def graph_community(G, resolution=10): # large resolution to have smaller communities
    directed = nx.is_directed(G)
    
    if directed:
        G_undirected = G.to_undirected()  # already returns a fresh graph; no extra .copy() needed
    else:
        G_undirected = G.copy()

    # Capped vendored Louvain, NOT nx.community.louvain_communities: the upstream
    # implementation never terminates on some float-weighted (echo-decay) snapshots
    # (e.g. AMLSim d1_echo3 snapshot 99/199). Bit-identical partition whenever
    # upstream terminates — see src/utils/louvain_capped.py.
    community_list = louvain_communities_capped(G_undirected, resolution=resolution, seed=1997)

    # Create a dictionary to map nodes to their community
    node_community = {}
    for idx, community in enumerate(community_list):
        for node in community:
            node_community[node] = idx

    # Create a new graph with only intra-community edges
    if directed:
        H = nx.DiGraph()
    else:
        H = nx.Graph()
        
    H.add_nodes_from(G.nodes(data=True))  # Add all nodes with their attributes

    # Add only edges that connect nodes within the same community
    for u, v in G.edges():
        if node_community[u] == node_community[v]:
            H.add_edge(u, v, **G[u][v])
        
    return(H)