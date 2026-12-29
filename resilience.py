# resilience.py
import copy
import networkx as nx
import numpy as np


class ResilienceMixin:
    """Анализ отказоустойчивости: критические узлы, структурный запас, сценарии."""

    def compute_critical_nodes(self, graph, count, vertex_capacities, threshold=0.0):
        destination_vertex = f"{count+1}_in"
        base_flow_graph = self.create_flow_graph(graph, vertex_capacities)
        base_flow, _ = self.compute_max_flow(base_flow_graph, '0_in', destination_vertex, use_cache=False)

        results = []
        for v in range(1, count + 1):
            if vertex_capacities[v] == float('inf'):
                continue
            test_caps = dict(vertex_capacities)
            test_caps[v] = 0
            test_graph = self.create_flow_graph(graph, test_caps)
            flow_without, _ = self.compute_max_flow(test_graph, '0_in', destination_vertex, use_cache=False)
            drop = (base_flow - flow_without) / base_flow * 100 if base_flow > 0 else 0.0
            results.append({
                'node': v,
                'flow_without': flow_without,
                'drop_pct': drop,
                'base_flow': base_flow
            })

        results.sort(key=lambda x: -x['drop_pct'])
        return results

    def compute_structural_reserve(self, graph, count, vertex_capacities, target_flow,
                                   cost_per_unit_capacity=1.0,
                                   cost_per_new_edge=1.0,
                                   strategy='mixed',
                                   budget_step=100,
                                   max_budget=100000):
        destination_vertex = f"{count+1}_in"
        base_flow_graph = self.create_flow_graph(graph, vertex_capacities)
        base_flow, _ = self.compute_max_flow(base_flow_graph, '0_in', destination_vertex, use_cache=False)
        if base_flow < target_flow:
            return None, 'base_flow_less_than_target'

        large_nodes = [i for i in range(1, count + 1)
                       if vertex_capacities[i] != float('inf') and vertex_capacities[i] >= 50]

        budget = 0
        while budget <= max_budget:
            if strategy == 'expand':
                caps = dict(vertex_capacities)
                extra = budget / max(len(large_nodes), 1)
                for v in large_nodes:
                    caps[v] = vertex_capacities[v] + extra * cost_per_unit_capacity
                ok = self._check_resilience(graph, count, caps, large_nodes, target_flow)

            elif strategy == 'bypass':
                extra_edges = []
                cap_per = (budget / max(len(large_nodes), 1)) * cost_per_new_edge
                for v in large_nodes:
                    extra_edges.append((0, v, cap_per))
                    extra_edges.append((v, count + 1, cap_per))
                ok = self._check_resilience_with_edges(graph, count, vertex_capacities,
                                                       large_nodes, extra_edges, target_flow)

            else:  # mixed
                half = budget / 2
                caps = dict(vertex_capacities)
                extra = half / max(len(large_nodes), 1)
                for v in large_nodes:
                    caps[v] = vertex_capacities[v] + extra * cost_per_unit_capacity
                extra_edges = []
                cap_per = (half / max(len(large_nodes), 1)) * cost_per_new_edge
                for v in large_nodes:
                    extra_edges.append((0, v, cap_per))
                    extra_edges.append((v, count + 1, cap_per))
                ok = self._check_resilience_with_edges(graph, count, caps,
                                                       large_nodes, extra_edges, target_flow)

            if ok:
                return budget, 'ok'
            budget += budget_step

        return None, 'max_budget_exceeded'

    def _check_resilience(self, graph, count, vertex_capacities, large_nodes, target_flow):
        destination_vertex = f"{count+1}_in"
        for v in large_nodes:
            test_caps = dict(vertex_capacities)
            test_caps[v] = 0
            test_graph = self.create_flow_graph(graph, test_caps)
            flow_without, _ = self.compute_max_flow(test_graph, '0_in', destination_vertex, use_cache=False)
            if flow_without < target_flow:
                return False
        return True

    def _check_resilience_with_edges(self, graph, count, vertex_capacities,
                                     large_nodes, extra_edges, target_flow):
        destination_vertex = f"{count+1}_in"
        extended = graph.copy()
        for u, v, cap in extra_edges:
            if extended.has_edge(u, v):
                old_cap = extended[u][v].get('capacity', float('inf'))
                if old_cap != float('inf'):
                    extended[u][v]['capacity'] = old_cap + cap
            else:
                extended.add_edge(u, v, capacity=cap)

        for v in large_nodes:
            test_caps = dict(vertex_capacities)
            test_caps[v] = 0
            test_graph = self.create_flow_graph(extended, test_caps)
            flow_without, _ = self.compute_max_flow(test_graph, '0_in', destination_vertex, use_cache=False)
            if flow_without < target_flow:
                return False
        return True