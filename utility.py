import argparse
import igraph as ig
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import copy
import statistics
from statistics import median, mean
from sklearn.metrics.cluster import normalized_mutual_info_score
import time
import seaborn as sns
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
sns.set_style("darkgrid")


# ### Requirements:
# - Result files in the following directories
# - file_to_readable.pkl
# - in fuzzyanon have a folder: "res_del_fuzzy"

repeat_comm = 20
top_k = 100

out_csv_dir = "./output_csv/"
out_figure_dir = "./output_figure/"

# Store values utility computation
util_dict_empty = {
    "nodes" : [],
    "edges" : [],
    "avg_deg" : [],
    "med_deg" : [],
    "min_deg" : [],
    "max_deg" : [],
    "clustering" : [],
    "components_num" : [],
    "components_size" : [],
    "assortativity" : [],
    "diameter" : [],
    "avgpath" : [],
    "community_stability" : [],
    "community_utility" : [],
    "community_normalized" : [],
    "community_diff" : [],
}
centrality_modes = ["between", "closeness", "degree"]
for m in centrality_modes:
    util_dict_empty["cent_" + m] = []

# 1. Get original and anonymized network

# Read deleted edges from file
def get_deleted_edges(file_del):
    del_edges = []
    with open(file_del, "r") as f:
        for ln in f:
            vals = ln.strip().split(",")
            # Ignore description lines
            if len(vals) < 2:
                continue
            try:
                src, trgt = int(vals[0]), int(vals[1])
            except:
                src, trgt = int(vals[1]), int(vals[2])
                
            del_edges.append((src, trgt))        
    return del_edges

# Read nauty graph
def get_edge_dict_nauty(file_name):
    edge_dict = {}
    with open(file_name) as f:
        for ln in f:
            if ln.startswith("!"):
                continue

            vals = ln[:-2].split(": ")
            src = int(vals[0].replace(":", ""))
            trgts = []

            if len(vals) > 1:
                valst = vals[1].split(" ")
                for trgt in valst:
                    trgts.append(int(trgt))
                if len(valst) == 0:
                    trgts.append(int(vals[1]))

            edge_dict[src] = trgts
    return edge_dict

# Read csv graph
def get_edge_dict_csv(file_name):
    edge_dict = {}
    with open(file_name) as f:
        for ln in f:
            vals = ln.strip().split(" ")
            src = int(vals[0])
            trgt = int(vals[1])
            if not src in edge_dict.keys():
                edge_dict[src] = []
            edge_dict[src].append(trgt)
    return edge_dict

# Create igraph object from input file
def get_igraph(file_name):
    if file_name.endswith(".csv"):
        edge_dict = get_edge_dict_csv(file_name)
    else:
        edge_dict = get_edge_dict_nauty(file_name)
    edges = [(start, end) for start in edge_dict.keys() for end in edge_dict[start]]
    edges = [edge for edge in edges if edge[0] > edge[1]]
    g = ig.Graph(edges= edges, directed = False)
    return g

# Read original graph, and create anonyized graph
# (called in main)
def get_graphs(f_network, f_del):
    # Read original graph
    g_orig = get_igraph(f_network)
    # Anonymized graph
    del_dict = get_deleted_edges(f_del)
    g_del = copy.deepcopy(g_orig)
    g_del.delete_edges(del_dict)
    return g_orig, g_del


### 2. Utility computation ###

# Degree stats
def get_degree_stats(g):
    all_degs = g.degree()
    num_degs = len(all_degs)
    assert(num_degs == g.vcount())
    min_deg = all_degs[0]
    max_deg = all_degs[0]
    sum_deg = 0

    for deg in all_degs:
        sum_deg += deg
        if min_deg > deg:
            min_deg = deg
        elif max_deg < deg:
            max_deg = deg
    return [float(sum_deg / num_degs), median(all_degs), min_deg, max_deg]
    
# Add statistic values to val_dict
def get_statistics(g, val_dict, mode="all"):
    # Nodes and edges
    val_dict["nodes"].append(g.vcount())
    val_dict["edges"].append(g.ecount())
    
    # Average degree
    degstats = get_degree_stats(g)
    val_dict["avg_deg"].append(degstats[0])
    val_dict["med_deg"].append(degstats[1])
    val_dict["min_deg"].append(degstats[2])
    val_dict["max_deg"].append(degstats[3])
    
    # Clustering coefficient
    val_dict["clustering"].append(g.transitivity_avglocal_undirected())
    # Nr. components
    val_dict["components_num"].append(len(g.components()))
    # Size largest component
    sizes = [len(i) for i in g.components()]
    giant_size = max(sizes)
    giant_frac = float(giant_size) / float(g.vcount())
    val_dict["components_size"].append(giant_frac)
    
    # Assortativity
    val_dict["assortativity"].append(g.assortativity_degree(directed=False))
    if mode == "basic":
        return val_dict
    # Diameter
    val_dict["diameter"].append(g.diameter(directed=False))
    # Average distance
    val_dict["avgpath"].append(g.average_path_length(directed=False))
    return val_dict


# Centrality computation
def get_topk_centrality(g, mode="between"):
    if mode == "between":
        centrality_vals = g.betweenness()
    elif mode == "closeness":
        centrality_vals = g.closeness()
    elif mode == "degree":
        centrality_vals = g.degree()
    else: #mode == "eigenvector":
        centrality_vals = g.eigenvector_centrality()
    return sorted(range(len(centrality_vals)), key=lambda i: centrality_vals[i])[-top_k:]

# Centrality: overlap
def get_similarity_topk(top1, top2):
    s1 = set(top1)
    s2 = set(top2)
    return len(set(s1).intersection(s2)) / len(s1)


# ## Community detection
def gen_comm_leiden(g):
    communities = g.community_leiden(objective_function="modularity")
    return communities.membership

## Generate community ids with consensus clustering
def gen_comm_ids(g, num_repeats=None):
    if num_repeats is None:
        num_repeats = repeat_comm
    # Run Leiden algorithm
    comm_vals = [gen_comm_leiden(g) for n in range(num_repeats)]
    return comm_vals

def get_nmi_communities(comm1, comm2):
    while len(comm1) > len(comm2):
        np.append(comm2, [-1])
    while len(comm2) > len(comm1):
        np.append(comm1, [-1])
    return normalized_mutual_info_score(comm1, comm2)

def get_nmi_stability(c1):
    nmis = []
    count_i = 0
    count_j = 0
    for comm1 in c1:
        count_i += 1
        for comm2 in c1:
            count_j += 1
            if count_i == count_j:
                continue
            nmis.append(get_nmi_communities(comm1, comm2))
    return statistics.mean(nmis)

def get_nmi_utility(c1, c2):
    nmis = []
    for comm1 in c1:
        for comm2 in c2:
            nmis.append(get_nmi_communities(comm1, comm2))
    return statistics.mean(nmis)

def get_similarity_communities(c1, c2):
    nmi_stability = get_nmi_stability(c1)
    nmi_utility = get_nmi_utility(c1, c2)
    # If nmi_utility is higher than nmi stability: value is 0.0
    nmi_normalized = min(1.0, nmi_utility / (nmi_stability + 0.00001))
    nmi_diff = max(0.0, nmi_utility - (nmi_stability + 0.00001))
    
    comm_res_dict = {
        "stability" : nmi_stability,
        "utility" : nmi_utility,
        "normalized" : nmi_normalized,
        "diff" : nmi_diff
    }
    return comm_res_dict

# 5. Here we actually compute utiltiy
def get_utility(g_orig, g_del):
    # Create dictionary
    util_dict = {}
    util_dict[0] = copy.deepcopy(util_dict_empty)
    util_dict[1] = copy.deepcopy(util_dict_empty)

    ### Values original graph
    util_dict[0]["community_stability"] = [1.0]
    util_dict[0]["community_utility"] = [1.0]
    util_dict[0]["community_normalized"] = [1.0]
    util_dict[0]["community_diff"] = [1.0]
    get_statistics(g_orig, util_dict[0])
    comm_orig = gen_comm_ids(g_orig)
    cent_orig = {}
    for m in centrality_modes:
        cent_orig[m] = get_topk_centrality(g_orig, m)
        util_dict[0]["cent_" + m] = [1.0]

    ### Values for anonymized graph
    get_statistics(g_del, util_dict[1])
    comm_del = gen_comm_ids(g_del)
        
    sim_comm = get_similarity_communities(comm_orig, comm_del)
    for key in sim_comm:
        util_dict[1]["community_" + str(key)].append(sim_comm[key])        
    for m in centrality_modes:
        cent_del = get_topk_centrality(g_del, m)
        val = get_similarity_topk(cent_del, cent_orig[m])
        util_dict[1]["cent_" + m].append(val)
    return util_dict

def plot_data(df, out_image):
    # Keep only numeric columns for percent difference
    numeric = df.select_dtypes(include=[np.number])

    orig = numeric.loc[0]
    anon = numeric.loc[1]

    # Percent difference relative to original row 0
    pct_diff = abs(anon - orig) / orig * 100

    # For community_diff, plot 1 - its value instead
    if 'community_diff' in pct_diff.index:
        pct_diff.loc['community_diff'] = 1 - anon['community_diff']

    # Remove invalid values caused by zeros or missing data
    pct_diff = pct_diff.replace([np.inf, -np.inf], np.nan).dropna()

    # Plot
    ax = pct_diff.plot(kind='bar', figsize=(12, 6))
    ax.axhline(y=5, color='red', linestyle='--', linewidth=2, label='5% threshold')
    ax.set_title('Percentage difference between original and anonymized network')
    ax.set_ylabel('Percent difference (%)')
    ax.set_xlabel('Metric')
    ax.legend()
    plt.xticks(rotation=45, ha='right')
    plt.savefig(out_image, dpi=300, bbox_inches="tight")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute graph utility metrics and plot anonymization differences"
    )
    parser.add_argument("network", help="Path to the network file (nauty or csv)")
    parser.add_argument("deleted", help="Path to the deleted-edges file")
    parser.add_argument(
        "-k", "--top-k", type=int, default=100,
        help="Top-k value for centrality overlap"
    )
    parser.add_argument(
        "-r", "--repeat-comm", type=int, default=20,
        help="Number of community detection repeats"
    )
    return parser.parse_args()

# 7. Main
def main():
    args = parse_args()

    file = args.network
    file_del = args.deleted

    if not os.path.isfile(file):
        raise FileNotFoundError(f"Network file not found: {file}")
    if not os.path.isfile(file_del):
        raise FileNotFoundError(f"Deleted edges file not found: {file_del}")
    # Always write results to file
    
    out_file = out_csv_dir + file_del.strip().split("/")[-1].split(".")[0] + ".csv"
    out_file_figure = out_figure_dir + file_del.strip().split("/")[-1].split(".")[0] + ".pdf"
    
    # Ensure output directories exist
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    os.makedirs(os.path.dirname(out_file_figure), exist_ok=True)
        
    global top_k, repeat_comm
    top_k = args.top_k
    repeat_comm = args.repeat_comm

    g_orig, g_del = get_graphs(file, file_del)

    start = time.time()
    util_dict = get_utility(g_orig, g_del)
    end = time.time()
    logger.info(f"Done! Time: {end-start:.2f}s")

    logger.info(f"Writing to {out_file}")
    df = pd.DataFrame.from_dict(util_dict, orient="index")
    df = df.reset_index().rename(columns={"index": "anonymized"})
    df = df.map(
        lambda v: v[0] if isinstance(v, list) and len(v) == 1
        else pd.NA if v == []
        else v
    )

    df.to_csv(out_file, index=False)
    logger.info(f"Plotting results and save to {out_file_figure}")
    plot_data(df, out_file_figure)
    logger.info("Done.")

if __name__ == "__main__":
    main()