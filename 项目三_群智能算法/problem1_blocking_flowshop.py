"""
Problem 1: Blocking Flow Shop Scheduling (Fm | block | Cmax)
Genetic Algorithm with Order Crossover (OX) and Swap Mutation
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import time as timer

def evaluate_blocking(order, proc):
    n = len(order)
    m = proc.shape[1]
    d_prev = np.zeros(m, dtype=int)
    d_curr = np.zeros(m, dtype=int)
    for idx, job in enumerate(order):
        for j in range(m):
            p = proc[job, j]
            if j == 0:
                s = d_prev[0] if idx > 0 else 0
            else:
                s = max(d_prev[j], d_curr[j - 1])
            c = s + p
            if j == m - 1:
                d_curr[j] = c
            else:
                d_curr[j] = max(c, d_prev[j + 1] if idx > 0 else c)
        d_prev[:] = d_curr[:]
    return d_curr[m - 1]

def evaluate_blocking_full(order, proc):
    n = len(order)
    m = proc.shape[1]
    d = np.zeros((n, m), dtype=int)
    for idx, job in enumerate(order):
        for j in range(m):
            p = proc[job, j]
            if j == 0:
                s = d[idx - 1, 0] if idx > 0 else 0
            else:
                s = max(d[idx - 1, j], d[idx, j - 1])
            c = s + p
            if j == m - 1:
                d[idx, j] = c
            else:
                d[idx, j] = max(c, d[idx - 1, j + 1] if idx > 0 else c)
    cmax = d[n - 1, m - 1]
    total_block = 0
    for idx in range(n):
        for j in range(m - 1):
            p = proc[order[idx], j]
            if idx == 0:
                sv = 0
            else:
                sv = max(d[idx - 1, j], d[idx, j - 1]) if j > 0 else d[idx - 1, 0]
            total_block += d[idx, j] - (sv + p)
    return cmax, total_block, d

def evaluate_nonblocking(order, proc):
    n = len(order)
    m = proc.shape[1]
    C = np.zeros((n, m), dtype=int)
    for idx, job in enumerate(order):
        for j in range(m):
            if idx == 0 and j == 0:
                C[idx, j] = proc[job, j]
            elif idx == 0:
                C[idx, j] = C[idx, j - 1] + proc[job, j]
            elif j == 0:
                C[idx, j] = C[idx - 1, j] + proc[job, j]
            else:
                C[idx, j] = max(C[idx - 1, j], C[idx, j - 1]) + proc[job, j]
    return C[n - 1, m - 1]

class GA_BlockedFlowShop:
    def __init__(self, proc, pop_size=80, elite_ratio=0.1,
                 cx_rate=0.9, mut_rate=0.15, max_gen=300):
        self.proc = proc
        self.n = proc.shape[0]
        self.m = proc.shape[1]
        self.pop_size = pop_size
        self.elite_size = max(2, int(pop_size * elite_ratio))
        self.cx_rate = cx_rate
        self.mut_rate = mut_rate
        self.max_gen = max_gen

    def init_pop(self):
        pop = []
        for _ in range(self.pop_size):
            ind = list(range(self.n))
            random.shuffle(ind)
            pop.append(ind)
        return pop

    def fitness(self, ind):
        return evaluate_blocking(ind, self.proc)

    def tournament_select(self, pop, scores, k=3):
        selected = random.sample(range(len(pop)), k)
        best = min(selected, key=lambda i: scores[i])
        return pop[best][:]

    def ox_crossover(self, p1, p2):
        size = len(p1)
        if random.random() > self.cx_rate:
            return p1[:], p2[:]
        a, b = sorted(random.sample(range(size), 2))
        c1 = [-1] * size
        c2 = [-1] * size
        c1[a:b+1] = p1[a:b+1]
        c2[a:b+1] = p2[a:b+1]
        ptr = (b + 1) % size
        for gene in p2[b+1:] + p2[:b+1]:
            if gene not in c1:
                c1[ptr] = gene
                ptr = (ptr + 1) % size
        ptr = (b + 1) % size
        for gene in p1[b+1:] + p1[:b+1]:
            if gene not in c2:
                c2[ptr] = gene
                ptr = (ptr + 1) % size
        return c1, c2

    def swap_mutation(self, ind):
        if random.random() < self.mut_rate:
            i, j = random.sample(range(len(ind)), 2)
            ind[i], ind[j] = ind[j], ind[i]
        return ind

    def run(self):
        pop = self.init_pop()
        scores = [self.fitness(ind) for ind in pop]
        best_idx = int(np.argmin(scores))
        best_ind = pop[best_idx][:]
        best_score = scores[best_idx]
        history = [best_score]

        for gen in range(self.max_gen):
            new_pop = []
            elite_indices = np.argsort(scores)[:self.elite_size]
            for idx in elite_indices:
                new_pop.append(pop[idx][:])

            while len(new_pop) < self.pop_size:
                p1 = self.tournament_select(pop, scores)
                p2 = self.tournament_select(pop, scores)
                c1, c2 = self.ox_crossover(p1, p2)
                c1 = self.swap_mutation(c1)
                c2 = self.swap_mutation(c2)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)

            pop = new_pop
            scores = [self.fitness(ind) for ind in pop]
            gen_best_idx = int(np.argmin(scores))
            if scores[gen_best_idx] < best_score:
                best_score = scores[gen_best_idx]
                best_ind = pop[gen_best_idx][:]
            history.append(best_score)

        return best_ind, best_score, history

def self_check():
    proc_test = np.array([[3, 9, 9], [3, 1, 1], [2, 9, 3]])
    order = [0, 1, 2]
    cmax = evaluate_blocking(order, proc_test)
    cmax_nb = evaluate_nonblocking(order, proc_test)
    print("=" * 60)
    print("自检算例验证")
    print("=" * 60)
    print(f"加工顺序: J1 -> J2 -> J3")
    print(f"阻塞模型 Cmax = {cmax} (期望 = 33)")
    print(f"非阻塞模型 Cmax = {cmax_nb} (期望 = 25)")
    assert cmax == 33, f"阻塞模型错误! 得到 {cmax}"
    assert cmax_nb == 25, f"非阻塞模型错误! 得到 {cmax_nb}"
    print("自检通过!\n")

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    self_check()

    print("=" * 60)
    print("正式算例: n=12, m=5")
    print("=" * 60)
    n, m = 12, 5
    proc = np.random.randint(1, 100, size=(n, m))
    print("加工时间矩阵:")
    for i in range(n):
        print(f"  J{i+1:2d}: {proc[i].tolist()}")

    start_t = timer.time()
    ga = GA_BlockedFlowShop(proc, pop_size=80, elite_ratio=0.1,
                            cx_rate=0.9, mut_rate=0.15, max_gen=300)
    best_order, best_cmax, history = ga.run()
    elapsed = timer.time() - start_t

    cmax_full, total_block, d_final = evaluate_blocking_full(best_order, proc)
    cmax_nb = evaluate_nonblocking(best_order, proc)

    print(f"\n最优排列: {[x+1 for x in best_order]}")
    print(f"阻塞模型 Cmax = {best_cmax}")
    print(f"非阻塞模型 Cmax = {cmax_nb}")
    print(f"总阻塞时间 = {total_block}")
    print(f"算法耗时: {elapsed:.2f}s")

    print("\n讨论:")
    print("  阻塞模型的最优排列通常与非阻塞模型不同。阻塞约束使得")
    print("  下游机器上加工时间长的工件会阻塞上游机器。因此阻塞模型")
    print("  倾向于将后续加工快的工件排在前面以减少阻塞时间。")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history, 'b-', linewidth=1)
    axes[0].set_xlabel('Generation')
    axes[0].set_ylabel('Best Cmax')
    axes[0].set_title('GA Convergence (Blocking Flow Shop)')
    axes[0].grid(True, alpha=0.3)

    colors = plt.cm.Set2(np.linspace(0, 1, m))
    for j in range(m):
        for idx, job in enumerate(best_order):
            p = proc[job, j]
            if idx == 0:
                sv = 0
            else:
                sv = max(d_final[idx - 1, j], d_final[idx, j - 1]) if j > 0 else d_final[idx - 1, 0]
            c_val = sv + p
            dep = d_final[idx, j]
            axes[1].barh(j, p, left=sv, height=0.6, color=colors[j], alpha=0.7,
                        edgecolor='black', linewidth=0.5)
            if dep - c_val > 0:
                axes[1].barh(j, dep - c_val, left=c_val, height=0.6, color='red', alpha=0.3,
                            edgecolor='red', linewidth=0.5)
            axes[1].text(sv + p / 2, j, f'J{job+1}', ha='center', va='center', fontsize=7)

    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Machine')
    axes[1].set_yticks(range(m))
    axes[1].set_yticklabels([f'M{j+1}' for j in range(m)])
    axes[1].set_title(f'Gantt Chart (Cmax={best_cmax}, Block={total_block})')
    axes[1].grid(True, alpha=0.3, axis='x')
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[j], alpha=0.7, label=f'M{j+1}') for j in range(m)]
    legend_elements.append(Patch(facecolor='red', alpha=0.3, label='Blocking'))
    axes[1].legend(handles=legend_elements, loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig('problem1_blocking_flowshop.png', dpi=150, bbox_inches='tight')
    print("\n图表已保存: problem1_blocking_flowshop.png")
