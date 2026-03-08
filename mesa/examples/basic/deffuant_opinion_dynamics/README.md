# Deffuant Opinion Dynamics

## Summary

An implementation of the Deffuant bounded confidence model of opinion dynamics. Agents hold a continuous opinion in [0, 1] and interact with random neighbors on a social network. Two agents only influence each other if their opinions differ by less than a threshold **epsilon** — if so, they nudge each other toward the middle by a factor **mu**.

This model demonstrates how local interaction rules produce global phenomena: depending on epsilon, the population converges to consensus, splits into two polarized camps, or fragments into many isolated clusters.

## How to Run

To install the dependencies use pip and the requirements.txt in this directory:

    $ pip install -r requirements.txt

To run the model interactively, in this directory, run the following command:

    $ solara run app.py

## Files

* [agents.py](agents.py): Defines `PersonAgent` with a continuous opinion attribute
* [model.py](model.py): Builds the network, initializes random opinions, handles pairwise interactions, and tracks cluster count
* [app.py](app.py): Solara based visualization with opinion histogram, per-agent scatter plot, and cluster count over time

## Further Reading

* Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000). Mixing beliefs among interacting agents. *Advances in Complex Systems*, 3, 87–98. https://doi.org/10.1142/S0219525900000078