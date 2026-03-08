"""
Deffuant Opinion Dynamics Model
================================

Models how opinions evolve in a social network through bounded confidence.
Agents hold a continuous opinion in [0, 1]. At each step, an agent picks
a random neighbor and — only if their opinions differ by less than epsilon
— they nudge each other toward the middle by a factor mu.

This produces a key emergent phenomenon: depending on epsilon, the
population either converges to consensus, splits into two or more
stable clusters (polarization), or fragments into many micro-clusters.

Reference:
    Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000).
    Mixing beliefs among interacting agents. Advances in Complex Systems, 3, 87-98.
"""

import networkx as nx

import mesa
from mesa import Model
from mesa.datacollection import DataCollector

from agents import PersonAgent


def number_of_clusters(model):
    """Count opinion clusters by grouping sorted opinions into epsilon-sized buckets."""
    opinions = sorted(a.opinion for a in model.agents)
    if not opinions:
        return 0
    clusters = 1
    for i in range(1, len(opinions)):
        if opinions[i] - opinions[i - 1] > model.epsilon:
            clusters += 1
    return clusters


class DeffuantModel(Model):
    """Opinion dynamics via bounded confidence on a social network.

    At each step, randomly selected pairs of connected agents interact if
    their opinion difference is below epsilon. Both agents move a fraction
    mu toward each other. Interaction is handled at the model level to
    ensure each pair updates exactly once per step.

    Attributes:
        num_nodes (int): Number of agents
        epsilon (float): Confidence threshold — agents only interact if
                         |opinion_i - opinion_j| < epsilon
        mu (float): Convergence rate in (0, 0.5] — how far agents move
                    toward each other (capped at 0.5 for stability)
        network (nx.Graph): Underlying social network
    """

    def __init__(
        self,
        num_nodes=100,
        avg_node_degree=4,
        epsilon=0.3,
        mu=0.5,
        network_type="barabasi_albert",
        rng=None,
    ):
        super().__init__(rng=rng)

        self.num_nodes = num_nodes
        self.epsilon = epsilon
        self.mu = min(mu, 0.5)  # cap at 0.5 for model stability

        # Build network
        if network_type == "barabasi_albert":
            self.network = nx.barabasi_albert_graph(
                num_nodes,
                max(1, avg_node_degree // 2),
                seed=self.random.randint(0, 2**31),
            )
        else:
            prob = avg_node_degree / num_nodes
            self.network = nx.erdos_renyi_graph(
                num_nodes, prob, seed=self.random.randint(0, 2**31)
            )

        # Assign uniformly random initial opinions, one per node
        opinions = [self.random.random() for _ in range(num_nodes)]
        agents = PersonAgent.create_agents(self, num_nodes, opinions)

        # Map network node ids to agent unique_ids
        agent_list = list(self.agents)
        self.network = nx.relabel_nodes(
            self.network,
            {node: agent_list[i].unique_id for i, node in enumerate(self.network.nodes())},
        )

        # Lookup dict used for neighbor interactions
        self.agents_by_id = {agent.unique_id: agent for agent in self.agents}

        self.datacollector = DataCollector(
            model_reporters={"Clusters": number_of_clusters},
            agent_reporters={"Opinion": "opinion"},
        )

        self.running = True
        self.datacollector.collect(self)

    def step(self):
        """Each step: shuffle agents, then process pairwise interactions.

        To avoid double-updates, each agent picks a random neighbor and
        interacts only if neither has already interacted this step.
        """
        # Reset interaction flags
        for agent in self.agents:
            agent.interacted = False

        # Shuffle agent order and attempt pairwise interactions
        agent_list = list(self.agents)
        self.random.shuffle(agent_list)

        for agent in agent_list:
            if agent.interacted:
                continue

            neighbors = list(self.network.neighbors(agent.unique_id))
            if not neighbors:
                continue

            other = self.agents_by_id[self.random.choice(neighbors)]
            if other.interacted:
                continue

            if abs(agent.opinion - other.opinion) < self.epsilon:
                diff = other.opinion - agent.opinion
                agent.opinion += self.mu * diff
                other.opinion -= self.mu * diff

            # Mark both as done for this step
            agent.interacted = True
            other.interacted = True

        self.datacollector.collect(self)


if __name__ == "__main__":
    model = DeffuantModel(num_nodes=100, epsilon=0.3, mu=0.5)
    model.run_for(200)
    print(f"Final clusters: {number_of_clusters(model)}")