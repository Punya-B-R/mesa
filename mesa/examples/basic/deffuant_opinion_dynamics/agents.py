from mesa import Agent


class PersonAgent(Agent):
    """An agent with a continuous opinion in [0, 1].

    In the Deffuant model, two agents interact only if the difference
    between their opinions is below a threshold (epsilon). When they
    interact, each moves a fraction (mu) of the way toward the other's
    opinion. Interaction is pairwise and symmetric, but handled at the
    model level to avoid double-updates.

    Attributes:
        opinion (float): Current opinion, in [0, 1]
        interacted (bool): Flag set by model to prevent double-update in one step
    """

    def __init__(self, model, opinion):
        super().__init__(model)
        self.opinion = opinion
        self.interacted = False