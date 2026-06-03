import ast, json, re
from pathlib import Path
import networkx as nx
import numpy as np
from CFF_model import IMM
from LoadData import load_graph, load_seed_sets

def x_var(utilities):
    s = sum(utilities)
    if s == 0: return 0.0
    return float(np.var([u / s for u in utilities]))

def main():
    # 1. JSON 前沿范围
    p = Path('zjx_results/youtube_emo/c_p=0.75 m_p=0.2 fc_ratio=0 fm_p=0 N=30 T=30.json')
    if not p.exists():
        print("No json result found.")
        return
    text = p.read_text(encoding='utf-8').strip()
    text = re.sub(r'\]\s*\{', ',{', text)
    data = json.loads(text)
    max_t = max(int(x['t']) for x in data)
    last = [x for x in data if int(x['t']) == max_t][-1]
    pop_objs = ast.literal_eval(last['pop_objs_dict'])
    vals = list(pop_objs.values())
    xs, ys = [v[1] for v in vals], [v[2] for v in vals]
    print(f"RPMFIM: {len(vals)} pts, sigma=[{min(xs):.6f}, {max(xs):.6f}], EV=[{min(ys):.6f}, {max(ys):.6f}]")
    print(f"hv_last={last['hv']}")

    # 2. 动态基线
    edge_list, G = load_graph('data/youtube/youtube-edges.txt', 'data/youtube/youtube-labels.txt')
    imm = IMM(G, 10, 0.1, 0.5, 1)
    imm.set_edge_prob(0.05)

    result_dir = Path('zjx_results/youtube_result')
    for label, fname in [('DE', 'De.txt'), ('DD', 'DD.txt'), ('IMM', 'IMM.txt'), ('WF', 'WF.txt')]:
        seed_file = result_dir / fname
        if not seed_file.exists():
            continue
        seed_sets = load_seed_sets(str(seed_file))
        if not seed_sets:
            continue
        ap, inf = imm.multi_process_MC_InfEst(edge_list, min(4, 8), list(seed_sets[0]), 2000)
        utilities = imm.ap2utility(ap)
        sigma = inf / G.nodes_number
        ev = x_var(utilities)
        print(f"{label}: sigma={sigma:.6f}, EV={ev:.6f}")

    # PR
    pr = nx.pagerank(G.graph)
    ranked = sorted(pr.items(), key=lambda item: (-item[1], item[0].nodeID))
    pr_seeds = [n.nodeID for n, _ in ranked[:10]]
    ap, inf = imm.multi_process_MC_InfEst(edge_list, min(4, 8), pr_seeds, 2000)
    utilities = imm.ap2utility(ap)
    sigma = inf / G.nodes_number
    ev = x_var(utilities)
    print(f"PR: sigma={sigma:.6f}, EV={ev:.6f}")

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()
