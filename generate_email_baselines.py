from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import random

import networkx as nx

ROOT = Path(__file__).resolve().parent

# SNAP Email-Eu-core 数据集常用文件名（脚本会在文件存在时自动读取）
EDGE_FILE = ROOT / "data" / "email" / "email-Eu-core.txt"
LABEL_FILE = ROOT / "data" / "email" / "email-Eu-core-department-labels.txt"

OUT_DIR = ROOT / "zjx_results" / "email_result"
K = 10

# IC 模型传播概率（与 EMEPF 论文中 Email 的设置一致：p=0.01）
PROPAGATION_PROB = 0.01

# Welfare Fairness 参数：0<alpha<1，越接近 1 越偏“总影响力”，越接近 0 越偏“公平”
WF_ALPHA = 0.5

# RR sets 数量：越大越稳，但越慢（可按需要调整）
RR_SETS = 20000


def load_directed_graph(edge_file: Path) -> nx.DiGraph:
    graph = nx.DiGraph()
    with edge_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            src, dst = map(int, line.split())
            graph.add_edge(src, dst)
    return graph


def load_communities(label_file: Path, graph: nx.DiGraph) -> dict[int, int]:
    """
    读取社区（群体）划分：node_id -> community_id

    兼容两种常见格式：
    1) 每行两个整数：<node_id> <community_id>
    2) 每行一个整数：按行号作为 node_id（0-based），内容为 community_id
    """
    if not label_file.exists():
        # 没有社区划分文件时，退化为“单一社区”（WF 就退化为普通 IM）
        return {node: 0 for node in graph.nodes()}

    mapping: dict[int, int] = {}
    with label_file.open("r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    # 尝试判定格式
    first_parts = lines[0].split()
    if len(first_parts) == 2:
        for ln in lines:
            node, cid = map(int, ln.split())
            mapping[node] = cid
    else:
        for idx, ln in enumerate(lines):
            mapping[idx] = int(ln)

    # 保险：把图里出现但标签里没有的点补成单独社区（尽量不让脚本崩）
    next_cid = (max(mapping.values()) + 1) if mapping else 0
    for node in graph.nodes():
        if node not in mapping:
            mapping[node] = next_cid
            next_cid += 1
    return mapping


def degree_baseline(graph: nx.DiGraph, k: int) -> list[int]:
    # Influence spreads along outgoing edges, so use out-degree for the degree heuristic.
    ranked = sorted(graph.out_degree(), key=lambda item: (-item[1], item[0]))
    return [node for node, _ in ranked[:k]]


def degree_discount_baseline(graph: nx.DiGraph, k: int, propagation_prob: float = 0.01) -> list[int]:
    # A practical directed-graph variant of Degree Discount: start from out-degree and
    # discount neighbors already covered by selected seeds.
    d = {node: graph.out_degree(node) for node in graph.nodes()}
    t = {node: 0 for node in graph.nodes()}
    dd = d.copy()
    seeds: list[int] = []
    seed_set = set()

    for _ in range(min(k, graph.number_of_nodes())):
        candidate = max(
            (node for node in graph.nodes() if node not in seed_set),
            key=lambda node: (dd[node], -node),
        )
        seeds.append(candidate)
        seed_set.add(candidate)

        for neighbor in graph.successors(candidate):
            if neighbor in seed_set:
                continue
            t[neighbor] += 1
            dd[neighbor] = d[neighbor] - 2 * t[neighbor] - (d[neighbor] - t[neighbor]) * t[neighbor] * propagation_prob

        for predecessor in graph.predecessors(candidate):
            if predecessor in seed_set:
                continue
            # Keep predecessor scores fresh in directed graphs where high out-degree
            # hubs can point to already selected targets.
            overlap = sum(1 for nbr in graph.successors(predecessor) if nbr in seed_set)
            dd[predecessor] = d[predecessor] - 2 * overlap - (d[predecessor] - overlap) * overlap * propagation_prob

    return seeds


def _generate_rr_set(
    graph: nx.DiGraph,
    root: int,
    p: float,
    rng: random.Random,
) -> set[int]:
    """
    生成一个 RR set（Reverse Reachable Set）：
    在反向图上做一次“带概率的 BFS”，模拟 live-edge graph 的反向可达集合。

    注：这里采用均匀传播概率 p（与 EMEPF/NeurIPS 2023 常用设置一致）。
    """
    rr: set[int] = {root}
    queue = [root]
    while queue:
        v = queue.pop()
        for u in graph.predecessors(v):
            if u in rr:
                continue
            if rng.random() <= p:
                rr.add(u)
                queue.append(u)
    return rr


def welfare_fairness_baseline(
    graph: nx.DiGraph,
    communities: dict[int, int],
    k: int,
    p: float = 0.01,
    alpha: float = 0.5,
    rr_sets: int = 20000,
    seed: int = 1,
) -> list[int]:
    """
    Welfare Fairness (WF) baseline（基于 NeurIPS 2023 的目标函数）：
        F_alpha(S) = sum_c n_c * u_c(S)^alpha
    其中 u_c(S) 是社区 c 内被影响节点的期望比例，alpha 控制“公平 vs 影响力”的权衡。

    实现方式：
    - 使用 RIS 生成 RR sets；
    - 用 “RR set 覆盖率” 估计每个社区的 u_c(S)；
    - 用贪心法选择 k 个种子点，使估计的 F_alpha 增量最大。

    说明：NeurIPS 2023 为了对 u_c(S)^alpha 做严格无偏估计，引入了更复杂的无偏估计器；
    这里实现的是工程上常用的 RR-set 估计 + 幂函数近似，作为可运行的 WF baseline。
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("WF_ALPHA 必须满足 0<alpha<1")

    rng = random.Random(seed)
    nodes = list(graph.nodes())
    if not nodes:
        return []

    # community sizes
    comm_nodes: dict[int, list[int]] = defaultdict(list)
    for v in nodes:
        comm_nodes[communities.get(v, 0)].append(v)
    n_c = {c: len(vs) for c, vs in comm_nodes.items()}

    # 1) 生成 RR sets，并记录每个 RR set 的 root community
    rr_list: list[set[int]] = []
    rr_root_comm: list[int] = []
    theta_c: dict[int, int] = defaultdict(int)

    for _ in range(rr_sets):
        root = rng.choice(nodes)
        rr = _generate_rr_set(graph, root=root, p=p, rng=rng)
        rr_list.append(rr)
        c = communities.get(root, 0)
        rr_root_comm.append(c)
        theta_c[c] += 1

    # 2) 倒排索引：node -> [rr_id...]
    node_to_rr: dict[int, list[int]] = defaultdict(list)
    for rid, rr in enumerate(rr_list):
        for v in rr:
            node_to_rr[v].append(rid)

    # 3) 贪心选种子
    covered = [False] * rr_sets  # RR set 是否已经被当前 seed set 覆盖
    covered_c: dict[int, int] = defaultdict(int)  # 每个社区被覆盖的 RR set 数

    seeds: list[int] = []
    seed_set: set[int] = set()

    # 预先构建候选集合（没有出现在任何 RR set 的节点，边际增益永远为 0）
    candidates = [v for v in nodes if node_to_rr.get(v)]

    for _ in range(min(k, len(candidates))):
        best_v = None
        best_gain = -1.0

        for v in candidates:
            if v in seed_set:
                continue

            # 统计该点能新增覆盖多少 RR sets（按社区分桶）
            delta_by_c: dict[int, int] = defaultdict(int)
            for rid in node_to_rr[v]:
                if covered[rid]:
                    continue
                delta_by_c[rr_root_comm[rid]] += 1

            if not delta_by_c:
                continue

            # 计算 WF 目标的边际增益
            gain = 0.0
            for c, delta in delta_by_c.items():
                denom = theta_c.get(c, 0)
                if denom <= 0:
                    continue
                before = covered_c[c] / denom
                after = (covered_c[c] + delta) / denom
                gain += n_c.get(c, 0) * (after**alpha - before**alpha)

            if gain > best_gain or (gain == best_gain and best_v is not None and v < best_v):
                best_gain = gain
                best_v = v

        if best_v is None:
            break

        # 应用 best_v
        seeds.append(best_v)
        seed_set.add(best_v)
        for rid in node_to_rr[best_v]:
            if covered[rid]:
                continue
            covered[rid] = True
            covered_c[rr_root_comm[rid]] += 1

    return seeds


def write_seed_file(path: Path, seeds: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for node in seeds:
            f.write(f"{node}\n")


def main() -> None:
    graph = load_directed_graph(EDGE_FILE)
    communities = load_communities(LABEL_FILE, graph)

    de_seeds = degree_baseline(graph, K)
    dd_seeds = degree_discount_baseline(graph, K, propagation_prob=PROPAGATION_PROB)
    wf_seeds = welfare_fairness_baseline(
        graph,
        communities=communities,
        k=K,
        p=PROPAGATION_PROB,
        alpha=WF_ALPHA,
        rr_sets=RR_SETS,
    )

    write_seed_file(OUT_DIR / "De.txt", de_seeds)
    write_seed_file(OUT_DIR / "DD.txt", dd_seeds)
    write_seed_file(OUT_DIR / "WF.txt", wf_seeds)

    print("De:", de_seeds)
    print("DD:", dd_seeds)
    print("WF:", wf_seeds)


if __name__ == "__main__":
    main()

