from sklearn.tree import DecisionTreeClassifier
import numpy as np
import random

from SCAD.config import SCADConfig
from SCAD.workflow import train_exp_sklearn_classifier
from SCAD.models.get_model import ClassifierProtocol
from failure_dependency_graph import FDG

np.random.seed(0)
random.seed(0)


def get_model(cdp: FDG, config: SCADConfig) -> ClassifierProtocol:
    return DecisionTreeClassifier(random_state=0, class_weight="balanced")


if __name__ == '__main__':
    train_exp_sklearn_classifier(SCADConfig().parse_args(), get_model)
