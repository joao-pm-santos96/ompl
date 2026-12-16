import pytest

from ompl import base as ob
from ompl import geometric as og

from geo_env import create_simple_setup


def configure_abitstar(planner):
    planner.setInitialInflationFactor(2.0)
    assert planner.getInitialInflationFactor() == 2.0


def configure_aitstar(planner):
    planner.enablePruning(False)
    assert not planner.isPruningEnabled()
    planner.setBatchSize(50)
    assert planner.getBatchSize() == 50


def configure_eitstar(planner):
    planner.setUseKNearest(False)
    assert not planner.getUseKNearest()


def configure_eirmstar(planner):
    planner.setStartGoalPruningThreshold(2)
    assert planner.getStartGoalPruningThreshold() == 2


def configure_blitstar(planner):
    planner.setRewireFactor(1.2)
    assert planner.getRewireFactor() == pytest.approx(1.2)


PLANNERS = [
    (og.ABITstar, configure_abitstar),
    (og.AITstar, configure_aitstar),
    (og.EITstar, configure_eitstar),
    (og.EIRMstar, configure_eirmstar),
    (og.BLITstar, configure_blitstar),
]


@pytest.mark.parametrize(
    "cls, configure", PLANNERS, ids=[cls.__name__ for cls, _ in PLANNERS]
)
def test_informed_tree_planner_finds_exact_solution(cls, configure):
    ss = create_simple_setup()
    planner = cls(ss.getSpaceInformation())
    configure(planner)
    ss.setPlanner(planner)
    ptc = ob.plannerOrTerminationCondition(
        ob.exactSolnPlannerTerminationCondition(ss.getProblemDefinition()),
        ob.timedPlannerTerminationCondition(3.0),
    )
    ss.solve(ptc)
    assert ss.haveExactSolutionPath()
