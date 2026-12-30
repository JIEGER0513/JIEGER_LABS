"""
Problem 2: VRPTW with Capacity & Soft Time Windows
Improved ACO with time-window-aware construction and hybrid local search
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import time as timer
from copy import deepcopy

def compute_route_cost(route, dist_matrix, demand, service_time, E, L, Q):
    if len(route) == 0:
        return 0, 0, 0, True
    load = sum(demand[i] for i in route)
    if load > Q:
        return float('inf'), float('inf'), load, False
    total_dist = 0
    penalty = 0
    current_time = 0
    prev = 0
    for cust in route:
        travel = dist_matrix[prev, cust]
        arrival = current_time + travel
        if arrival < E[cust]:
            current_time = E[cust] + service_time[cust]
        else:
            if arrival > L[cust]:
                penalty += (arrival - L[cust])
            current_time = arrival + service_time[cust]
        total_dist += dist_matrix[prev, cust]
        prev = cust
    total_dist += dist_matrix[prev, 0]
    return penalty, total_dist, load, True

def evaluate_solution(routes, dist_matrix, demand, service_time, E, L, Q, max_vehicles):
    total_penalty = 0
    total_dist = 0
    used_vehicles = 0
    all_feasible = True
    visited = set()
    for route in routes:
        if len(route) == 0:
            continue
        used_vehicles += 1
        pen, dist, load, feasible = compute_route_cost(route, dist_matrix, demand, service_time, E, L, Q)
        if not feasible:
            all_feasible = False
        total_penalty += pen
        total_dist += dist
        for c in route:
            visited.add(c)
    for i in range(1, len(demand)):
        if i not in visited:
            all_feasible = False
    if used_vehicles > max_vehicles:
        all_feasible = False
    return total_penalty, total_dist, used_vehicles, all_feasible

def split_giant_tour(giant, dist_matrix, demand, service_time, E, L, Q, max_vehicles):
    routes = []
    current_route = []
    current_load = 0
    current_time = 0
    prev = 0
    for cust in giant:
        travel = dist_matrix[prev, cust]
        arrival = current_time + travel
        if arrival < E[cust]:
            depart = E[cust] + service_time[cust]
        else:
            depart = arrival + service_time[cust]
        new_load = current_load + demand[cust]
        if new_load > Q:
            if current_route:
                routes.append(current_route)
            current_route = [cust]
            current_load = demand[cust]
            current_time = dist_matrix[0, cust]
            if current_time < E[cust]:
                current_time = E[cust] + service_time[cust]
            else:
                current_time = current_time + service_time[cust]
            prev = cust
        else:
            current_route.append(cust)
            current_load = new_load
            current_time = depart
            prev = cust
    if current_route:
        routes.append(current_route)
    return routes

def two_opt_route(route, dist_matrix, demand, service_time, E, L, Q):
    if len(route) <= 2:
        return route[:]
    best = route[:]
    _, best_d, _, _ = compute_route_cost(best, dist_matrix, demand, service_time, E, L, Q)
    improved = True
    iters = 0
    while improved and iters < 50:
        improved = False
        iters += 1
        for i in range(len(best) - 1):
            for j in range(i + 2, len(best)):
                new = best[:i+1] + best[i+1:j+1][::-1] + best[j+1:]
                _, nd, _, f = compute_route_cost(new, dist_matrix, demand, service_time, E, L, Q)
                if f and nd < best_d:
                    best = new
                    best_d = nd
                    improved = True
    return best

def or_opt_route(route, dist_matrix, demand, service_time, E, L, Q):
    if len(route) <= 2:
        return route[:]
    best = route[:]
    _, best_d, _, _ = compute_route_cost(best, dist_matrix, demand, service_time, E, L, Q)
    improved = True
    while improved:
        improved = False
        for seg in [1, 2, 3]:
            for i in range(len(best) - seg + 1):
                block = best[i:i+seg]
                rest = best[:i] + best[i+seg:]
                for j in range(len(rest) + 1):
                    cand = rest[:j] + block + rest[j:]
                    if cand == best:
                        continue
                    _, nd, _, f = compute_route_cost(cand, dist_matrix, demand, service_time, E, L, Q)
                    if f and nd < best_d:
                        best = cand
                        best_d = nd
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
    return best

def relocate_customer(routes, dist_matrix, demand, service_time, E, L, Q):
    improved = True
    while improved:
        improved = False
        for i in range(len(routes)):
            if len(routes[i]) == 0:
                continue
            for ci in range(len(routes[i])):
                cust = routes[i][ci]
                new_ri = routes[i][:ci] + routes[i][ci+1:]
                for j in range(len(routes)):
                    if i == j:
                        continue
                    for cj in range(len(routes[j]) + 1):
                        new_rj = routes[j][:cj] + [cust] + routes[j][cj:]
                        new_routes = routes[:]
                        new_routes[i] = new_ri
                        new_routes[j] = new_rj
                        p1, _, _, f1 = compute_route_cost(new_ri, dist_matrix, demand, service_time, E, L, Q)
                        p2, _, _, f2 = compute_route_cost(new_rj, dist_matrix, demand, service_time, E, L, Q)
                        if f1 and f2:
                            old_p1, _, _, _ = compute_route_cost(routes[i], dist_matrix, demand, service_time, E, L, Q)
                            old_p2, _, _, _ = compute_route_cost(routes[j], dist_matrix, demand, service_time, E, L, Q)
                            if p1 + p2 < old_p1 + old_p2:
                                routes = new_routes
                                improved = True
                                break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
    return routes

class ACO_VRPTW:
    def __init__(self, n_customers, dist_matrix, demand, service_time,
                 E, L, Q, max_vehicles,
                 n_ants=25, max_iter=150, alpha=1.0, beta=2.5,
                 rho=0.1, Q_aco=100):
        self.n = n_customers
        self.dist = dist_matrix
        self.demand = demand
        self.st = service_time
        self.E = E
        self.L = L
        self.Q = Q
        self.max_vehicles = max_vehicles
        self.n_ants = n_ants
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q_aco = Q_aco
        self.pheromone = np.ones((n_customers + 1, n_customers + 1)) * 0.1
        self.eta_dist = np.zeros((n_customers + 1, n_customers + 1))
        for i in range(n_customers + 1):
            for j in range(n_customers + 1):
                if i != j and dist_matrix[i, j] > 0:
                    self.eta_dist[i][j] = 1.0 / dist_matrix[i, j]

    def _build_one_route(self, visited, max_load):
        route = []
        load = 0
        current = 0
        current_time = 0
        while load < max_load:
            candidates = []
            scores = []
            for j in range(1, self.n + 1):
                if j in visited:
                    continue
                if load + self.demand[j] > self.Q:
                    continue
                travel = self.dist[current, j]
                arrival = current_time + travel

                # Check if we can arrive before L_j (with some margin)
                if arrival > self.L[j] + 20:
                    continue

                tau = self.pheromone[current][j] ** self.alpha
                eta = self.eta_dist[current][j] ** self.beta

                # Time window fitness: prefer customers where we arrive in window
                if arrival <= self.E[j]:
                    tw_score = 1.5  # early arrival, can wait
                elif arrival <= self.L[j]:
                    tw_score = 1.0  # in window
                else:
                    tw_score = 0.3  # late

                # Prefer customers with tighter windows (more urgent)
                window_width = self.L[j] - self.E[j]
                if window_width < 40:
                    urgency = 1.3
                else:
                    urgency = 1.0

                score = tau * eta * tw_score * urgency
                candidates.append(j)
                scores.append(max(score, 1e-10))

            if not candidates:
                break

            total = sum(scores)
            probs = [s / total for s in scores]
            idx = np.random.choice(len(candidates), p=probs)
            next_cust = candidates[idx]

            route.append(next_cust)
            visited.add(next_cust)
            load += self.demand[next_cust]

            travel = self.dist[current, next_cust]
            arrival = current_time + travel
            if arrival < self.E[next_cust]:
                current_time = self.E[next_cust] + self.st[next_cust]
            else:
                current_time = arrival + self.st[next_cust]
            current = next_cust

        return route, current_time

    def _build_giant_tour(self):
        visited = set()
        giant = []
        safety = 0
        while len(visited) < self.n and safety < 100:
            safety += 1
            route, _ = self._build_one_route(visited, self.Q * 0.95)
            giant.extend(route)
        # Add any unvisited customers
        for c in range(1, self.n + 1):
            if c not in visited:
                giant.append(c)
        return giant

    def _update_pheromone(self, best_giant, best_penalty, best_dist):
        self.pheromone *= (1 - self.rho)
        routes = split_giant_tour(best_giant, self.dist, self.demand,
                                  self.st, self.E, self.L, self.Q, self.max_vehicles)
        if best_penalty == 0:
            deposit = self.Q_aco / (1 + best_dist)
        else:
            deposit = self.Q_aco / (1 + best_penalty * 5 + best_dist)
        for route in routes:
            prev = 0
            for cust in route:
                self.pheromone[prev][cust] += deposit
                self.pheromone[cust][prev] += deposit
                prev = cust
            self.pheromone[prev][0] += deposit
            self.pheromone[0][prev] += deposit
        self.pheromone = np.clip(self.pheromone, 0.01, 10.0)

    def run(self):
        best_giant = None
        best_penalty = float('inf')
        best_dist = float('inf')
        best_routes = []
        history = []

        for iteration in range(self.max_iter):
            iter_best_giant = None
            iter_best_penalty = float('inf')
            iter_best_dist = float('inf')

            for _ in range(self.n_ants):
                giant = self._build_giant_tour()
                routes = split_giant_tour(giant, self.dist, self.demand,
                                          self.st, self.E, self.L, self.Q, self.max_vehicles)

                # Local search per route
                opt_routes = []
                for r in routes:
                    r = two_opt_route(r, self.dist, self.demand, self.st, self.E, self.L, self.Q)
                    opt_routes.append(r)

                pen, dist, n_veh, feasible = evaluate_solution(
                    opt_routes, self.dist, self.demand, self.st,
                    self.E, self.L, self.Q, self.max_vehicles)

                if pen < best_penalty or (pen == best_penalty and dist < best_dist):
                    best_penalty = pen
                    best_dist = dist
                    best_giant = giant[:]
                    best_routes = deepcopy(opt_routes)

                if feasible and (pen < iter_best_penalty or (pen == iter_best_penalty and dist < iter_best_dist)):
                    iter_best_penalty = pen
                    iter_best_dist = dist
                    iter_best_giant = giant

            if iter_best_giant is not None:
                self._update_pheromone(iter_best_giant, iter_best_penalty, iter_best_dist)

            history.append((best_penalty, best_dist))
            if (iteration + 1) % 20 == 0:
                print(f"  Iter {iteration+1:3d}: penalty={best_penalty:.0f}, dist={best_dist:.1f}")

        return best_routes, best_penalty, best_dist, history

def generate_instance(n_customers=20, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    coords = np.random.rand(n_customers + 1, 2) * 100
    dist_matrix = np.zeros((n_customers + 1, n_customers + 1))
    for i in range(n_customers + 1):
        for j in range(n_customers + 1):
            dist_matrix[i, j] = np.sqrt(np.sum((coords[i] - coords[j]) ** 2))
    demand = np.zeros(n_customers + 1, dtype=int)
    for i in range(1, n_customers + 1):
        demand[i] = random.randint(1, 10)
    service_time = np.zeros(n_customers + 1)
    for i in range(1, n_customers + 1):
        service_time[i] = random.randint(5, 15)
    E = np.zeros(n_customers + 1)
    L = np.zeros(n_customers + 1)
    for i in range(1, n_customers + 1):
        E[i] = random.randint(0, 50)
        L[i] = E[i] + random.randint(30, 80)
    return coords, dist_matrix, demand, service_time, E, L

if __name__ == "__main__":
    n_cust = 20
    Q = 40
    max_vehicles = 4

    coords, dist_matrix, demand, service_time, E, L = generate_instance(n_cust, seed=42)

    print("=" * 60)
    print("VRPTW: 20 customers, 4 vehicles, Q=40")
    print("=" * 60)
    print(f"\nCustomer data:")
    print(f"{'No':>4s} {'Demand':>7s} {'Service':>8s} {'E_i':>6s} {'L_i':>6s}")
    for i in range(1, n_cust + 1):
        print(f"{i:4d} {demand[i]:7d} {service_time[i]:8.0f} {E[i]:6.0f} {L[i]:6.0f}")
    print(f"\nTotal demand: {sum(demand[1:])}, Vehicle Q: {Q}, Min vehicles: {(sum(demand[1:]) + Q - 1) // Q}")

    start_t = timer.time()
    aco = ACO_VRPTW(n_cust, dist_matrix, demand, service_time, E, L, Q, max_vehicles,
                    n_ants=10, max_iter=80, alpha=1.0, beta=2.5, rho=0.1, Q_aco=100)
    best_routes, best_penalty, best_dist, history = aco.run()
    elapsed = timer.time() - start_t

    print(f"\n{'='*60}")
    print("Best Solution:")
    print(f"{'='*60}")
    print(f"Total late penalty: {best_penalty:.0f}")
    print(f"Total distance: {best_dist:.1f}")
    print(f"Vehicles used: {len([r for r in best_routes if len(r) > 0])}")

    for i, route in enumerate(best_routes):
        if len(route) == 0:
            continue
        pen, dist, load, _ = compute_route_cost(route, dist_matrix, demand, service_time, E, L, Q)
        print(f"\n  Route {i+1} (load={load}, dist={dist:.1f}, penalty={pen:.0f}):")
        print(f"    0 -> {' -> '.join(str(c) for c in route)} -> 0")
        current_time = 0
        prev = 0
        for c in route:
            travel = dist_matrix[prev, c]
            arrival = current_time + travel
            wait = max(0, E[c] - arrival)
            late = max(0, arrival - L[c])
            dep = max(arrival, E[c]) + service_time[c]
            print(f"      Arrive C{c}: t={arrival:.0f}, wait={wait:.0f}, late={late:.0f}, leave={dep:.0f}")
            current_time = dep
            prev = c

    print(f"\nAlgorithm time: {elapsed:.2f}s")

    pen_hist = [h[0] for h in history]
    dist_hist = [h[1] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(pen_hist, 'r-', linewidth=1)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Best Late Penalty')
    axes[0].set_title('ACO Convergence (Penalty)')
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(dist_hist, 'b-', linewidth=1)
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Best Distance')
    axes[1].set_title('ACO Convergence (Distance)')
    axes[1].grid(True, alpha=0.3)
    axes[2].scatter(coords[0, 0], coords[0, 1], c='red', s=200, zorder=5, marker='s', label='Depot')
    axes[2].scatter(coords[1:, 0], coords[1:, 1], c='blue', s=60, zorder=5, marker='o', label='Customers')
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(best_routes), 1)))
    for i, route in enumerate(best_routes):
        if len(route) == 0:
            continue
        x = [0] + list(route) + [0]
        xc = [coords[c, 0] for c in x]
        yc = [coords[c, 1] for c in x]
        axes[2].plot(xc, yc, '-o', color=colors[i], linewidth=1.5, markersize=4, alpha=0.7)
    for i in range(1, n_cust + 1):
        axes[2].annotate(str(i), (coords[i, 0], coords[i, 1]), textcoords="offset points", xytext=(3, 3), fontsize=7)
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    axes[2].set_title(f'Best Routes (penalty={best_penalty:.0f}, dist={best_dist:.1f})')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('problem2_vrptw.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved: problem2_vrptw.png")
