import solara
from matplotlib.figure import Figure

from mesa.visualization import SolaraViz, make_plot_component
from model import DeffuantModel, number_of_clusters


def make_opinion_histogram(model):
    """Histogram of current opinion distribution."""
    fig = Figure(figsize=(6, 4))
    fig.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.92)
    ax = fig.add_subplot(111)

    opinions = [agent.opinion for agent in model.agents]
    ax.hist(opinions, bins=20, range=(0, 1), color="#e63946", edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Opinion", fontsize=10)
    ax.set_ylabel("Number of agents", fontsize=10)
    ax.set_title("Opinion Distribution", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.98, 0.95,
        f"Clusters: {number_of_clusters(model)}",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=9,
        color="#457b9d",
    )
    return solara.FigureMatplotlib(fig)


def make_opinion_scatter(model):
    """Scatter of each agent's opinion — shows clustering clearly."""
    fig = Figure(figsize=(6, 4))
    fig.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.92)
    ax = fig.add_subplot(111)

    agents = list(model.agents)
    ids = [a.unique_id for a in agents]
    opinions = [a.opinion for a in agents]

    ax.scatter(ids, opinions, s=8, color="#e63946", alpha=0.6)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Agent ID", fontsize=10)
    ax.set_ylabel("Opinion", fontsize=10)
    ax.set_title("Agent Opinions", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return solara.FigureMatplotlib(fig)


ClusterPlot = make_plot_component({"Clusters": "#457b9d"})

model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "num_nodes": {
        "type": "SliderInt",
        "value": 100,
        "label": "Number of agents",
        "min": 20,
        "max": 300,
        "step": 10,
    },
    "avg_node_degree": {
        "type": "SliderInt",
        "value": 4,
        "label": "Avg. connections per agent",
        "min": 2,
        "max": 10,
        "step": 1,
    },
    "epsilon": {
        "type": "SliderFloat",
        "value": 0.3,
        "label": "Epsilon (confidence threshold)",
        "min": 0.05,
        "max": 0.5,
        "step": 0.05,
    },
    "mu": {
        "type": "SliderFloat",
        "value": 0.5,
        "label": "Mu (convergence rate)",
        "min": 0.1,
        "max": 0.5,
        "step": 0.05,
    },
    "network_type": {
        "type": "Select",
        "value": "barabasi_albert",
        "values": ["barabasi_albert", "erdos_renyi"],
        "label": "Network type",
    },
}

model = DeffuantModel()

page = SolaraViz(
    model,
    components=[make_opinion_histogram, make_opinion_scatter, ClusterPlot],
    model_params=model_params,
    name="Deffuant Opinion Dynamics",
)
page  # noqa