# algorithms.py
import numpy as np
import random


class AlgorithmsMixin:
    """Две эвристики распределения ресурсов: Regret+LS и GRASP+LS."""

    def regret_algorithm(self, graph, count, vertex_capacities, budget, flow_value, proportions, regret_weight=0.5):
        resources = np.zeros(count + 1)
        current_capacities = dict(vertex_capacities)
        remaining_budget = budget
        step = self.step
        destination_vertex = f"{count+1}_in"

        if budget > 100000:
            step = 100
        elif budget > 10000:
            step = 50

        while remaining_budget >= step:
            candidates = []

            for i in range(1, count + 1):
                if current_capacities[i] == float('inf'):
                    continue
                if proportions[i][1] > 0:
                    continue

                current_investment = resources[i]
                new_investment = current_investment + step
                new_capacity = vertex_capacities[i] + 2 * np.sqrt(new_investment)

                test_capacities = dict(current_capacities)
                test_capacities[i] = new_capacity

                test_flow_graph = self.create_flow_graph(graph, test_capacities)
                test_flow_value, _ = self.compute_max_flow(test_flow_graph, '0_in', destination_vertex, use_cache=True)

                increase = test_flow_value - flow_value
                candidates.append((i, increase, new_capacity, new_investment))

            if not candidates:
                break

            candidates.sort(key=lambda x: -x[1])
            best_gain = candidates[0][1]

            for idx, (vertex, gain, new_cap, inv) in enumerate(candidates):
                regret = best_gain - gain
                candidates[idx] = (vertex, gain + regret_weight * regret, new_cap, inv, regret)

            candidates.sort(key=lambda x: -x[1])

            best_vertex = candidates[0][0]
            best_new_capacity = candidates[0][2]

            resources[best_vertex] += step
            current_capacities[best_vertex] = best_new_capacity
            flow_value += candidates[0][1]
            remaining_budget -= step

            flow_graph = self.create_flow_graph(graph, current_capacities)
            test_flow_value, test_flow_dict = self.compute_max_flow(flow_graph, '0_in', destination_vertex, use_cache=False)
            new_loads = {}
            for start in test_flow_dict:
                node_id_str = start.split('_')[0]
                try:
                    node_id = int(node_id_str)
                    new_loads[node_id] = sum(test_flow_dict[start].values())
                    new_loads[node_id] = np.nan_to_num(new_loads[node_id])
                except ValueError:
                    continue
            for node in range(1, count + 1):
                proportions[node] = [new_loads.get(node, 0), current_capacities.get(node, 0) - new_loads.get(node, 0)]

        if remaining_budget > 0:
            for i in range(1, count + 1):
                if current_capacities[i] != float('inf') and proportions[i][1] == 0:
                    resources[i] += remaining_budget
                    current_capacities[i] = vertex_capacities[i] + 2 * np.sqrt(resources[i])
                    remaining_budget = 0
                    break
            else:
                for i in range(1, count + 1):
                    if current_capacities[i] != float('inf'):
                        resources[i] += remaining_budget
                        current_capacities[i] = vertex_capacities[i] + 2 * np.sqrt(resources[i])
                        remaining_budget = 0
                        break

        return resources, current_capacities, flow_value, proportions

    def grasp_construction(self, graph, count, vertex_capacities, budget, flow_value, proportions, alpha=None):
        if alpha is None:
            alpha = self.grasp_alpha

        resources = np.zeros(count + 1)
        current_capacities = dict(vertex_capacities)
        remaining_budget = budget
        step = self.step
        destination_vertex = f"{count+1}_in"

        if budget > 100000:
            step = 100
        elif budget > 10000:
            step = 50

        while remaining_budget >= step:
            candidates = []

            for i in range(1, count + 1):
                if current_capacities[i] == float('inf'):
                    continue
                if proportions[i][1] > 0:
                    continue

                current_investment = resources[i]
                new_investment = current_investment + step
                new_capacity = vertex_capacities[i] + 2 * np.sqrt(new_investment)

                test_capacities = dict(current_capacities)
                test_capacities[i] = new_capacity

                test_flow_graph = self.create_flow_graph(graph, test_capacities)
                test_flow_value, _ = self.compute_max_flow(test_flow_graph, '0_in', destination_vertex, use_cache=True)

                increase = test_flow_value - flow_value
                candidates.append((i, increase, new_capacity))

            if not candidates:
                break

            candidates.sort(key=lambda x: -x[1])

            best_gain = candidates[0][1]
            worst_gain = candidates[-1][1]

            if best_gain == worst_gain:
                threshold = best_gain
            else:
                threshold = best_gain - alpha * (best_gain - worst_gain)

            rcl = [c for c in candidates if c[1] >= threshold]

            selected = random.choice(rcl)
            best_vertex = selected[0]
            best_new_capacity = selected[2]

            resources[best_vertex] += step
            current_capacities[best_vertex] = best_new_capacity
            flow_value += selected[1]
            remaining_budget -= step

            flow_graph = self.create_flow_graph(graph, current_capacities)
            test_flow_value, test_flow_dict = self.compute_max_flow(flow_graph, '0_in', destination_vertex, use_cache=False)
            new_loads = {}
            for start in test_flow_dict:
                node_id_str = start.split('_')[0]
                try:
                    node_id = int(node_id_str)
                    new_loads[node_id] = sum(test_flow_dict[start].values())
                    new_loads[node_id] = np.nan_to_num(new_loads[node_id])
                except ValueError:
                    continue
            for node in range(1, count + 1):
                proportions[node] = [new_loads.get(node, 0), current_capacities.get(node, 0) - new_loads.get(node, 0)]

        if remaining_budget > 0:
            for i in range(1, count + 1):
                if current_capacities[i] != float('inf') and proportions[i][1] == 0:
                    resources[i] += remaining_budget
                    current_capacities[i] = vertex_capacities[i] + 2 * np.sqrt(resources[i])
                    remaining_budget = 0
                    break
            else:
                for i in range(1, count + 1):
                    if current_capacities[i] != float('inf'):
                        resources[i] += remaining_budget
                        current_capacities[i] = vertex_capacities[i] + 2 * np.sqrt(resources[i])
                        remaining_budget = 0
                        break

        return resources, current_capacities, flow_value, proportions

    def local_search_only(self, resources, current_capacities, flow_value, graph, count, vertex_capacities, proportions):
        improved = True
        iterations = 0
        max_iterations = self.ls_iterations
        destination_vertex = f"{count+1}_in"

        while improved and iterations < max_iterations:
            iterations += 1
            improved = False
            best_improvement = 0
            best_move = None

            for i in range(1, count + 1):
                if current_capacities[i] == float('inf') or resources[i] < self.step:
                    continue

                for j in range(1, count + 1):
                    if i == j or current_capacities[j] == float('inf'):
                        continue

                    step = min(self.step, resources[i])
                    if step == 0:
                        continue

                    test_resources = resources.copy()
                    test_resources[i] -= step
                    test_resources[j] += step

                    test_capacities = dict(vertex_capacities)
                    for k in range(1, count + 1):
                        if test_capacities[k] != float('inf'):
                            test_capacities[k] = vertex_capacities[k] + 2 * np.sqrt(test_resources[k])

                    test_flow_graph = self.create_flow_graph(graph, test_capacities)
                    test_flow_value, _ = self.compute_max_flow(test_flow_graph, '0_in', destination_vertex, use_cache=False)

                    increase = test_flow_value - flow_value

                    if increase > best_improvement:
                        best_improvement = increase
                        best_move = (i, j, step, test_resources, test_capacities, test_flow_value)

            if best_move and best_improvement > 0:
                i, j, step, new_resources, new_capacities, new_flow = best_move
                resources = new_resources
                current_capacities = new_capacities
                flow_value = new_flow
                improved = True

                flow_graph = self.create_flow_graph(graph, current_capacities)
                test_flow_value, test_flow_dict = self.compute_max_flow(flow_graph, '0_in', destination_vertex, use_cache=False)
                new_loads = {}
                for start in test_flow_dict:
                    node_id_str = start.split('_')[0]
                    try:
                        node_id = int(node_id_str)
                        new_loads[node_id] = sum(test_flow_dict[start].values())
                        new_loads[node_id] = np.nan_to_num(new_loads[node_id])
                    except ValueError:
                        continue
                for node in range(1, count + 1):
                    proportions[node] = [new_loads.get(node, 0), current_capacities.get(node, 0) - new_loads.get(node, 0)]

        return resources, current_capacities, flow_value, proportions

    def regret_with_local_search(self, graph, count, vertex_capacities, budget, flow_value, proportions):
        resources, current_capacities, flow_value, proportions = self.regret_algorithm(
            graph, count, vertex_capacities, budget, flow_value, proportions, regret_weight=0.5
        )
        resources, current_capacities, flow_value, proportions = self.local_search_only(
            resources, current_capacities, flow_value, graph, count, vertex_capacities, proportions
        )
        return resources, current_capacities, flow_value, proportions

    def grasp_with_local_search(self, graph, count, vertex_capacities, budget, flow_value, proportions, alpha=None):
        if alpha is None:
            alpha = self.grasp_alpha
        resources, current_capacities, flow_value, proportions = self.grasp_construction(
            graph, count, vertex_capacities, budget, flow_value, proportions, alpha=alpha
        )
        resources, current_capacities, flow_value, proportions = self.local_search_only(
            resources, current_capacities, flow_value, graph, count, vertex_capacities, proportions
        )
        return resources, current_capacities, flow_value, proportions