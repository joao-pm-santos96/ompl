import pytest

from ompl import geometric as og

from geo_env import create_simple_setup


def configure_range(planner):
    planner.setRange(0.3)
    assert planner.getRange() == pytest.approx(0.3)


def configure_goal_bias(planner):
    planner.setGoalBias(0.1)
    assert planner.getGoalBias() == pytest.approx(0.1)


def configure_stride(planner):
    planner.setDegree(12)
    assert planner.getDegree() == 12
    configure_range(planner)


PLANNERS = [
    (og.SBL, configure_range),
    (og.EST, configure_goal_bias),
    (og.BiEST, configure_range),
    (og.ProjEST, configure_goal_bias),
    (og.PDST, configure_goal_bias),
    (og.STRIDE, configure_stride),
]


@pytest.mark.parametrize(
    "cls, configure", PLANNERS, ids=[cls.__name__ for cls, _ in PLANNERS]
)
def test_projection_planner_finds_exact_solution(cls, configure):
    ss = create_simple_setup()
    planner = cls(ss.getSpaceInformation())
    configure(planner)
    ss.setPlanner(planner)
    ss.solve(10.0)
    assert ss.haveExactSolutionPath()


@pytest.mark.parametrize("cls", [og.SBL, og.ProjEST, og.PDST, og.STRIDE])
def test_projection_planner_uses_default_projection(cls):
    ss = create_simple_setup()
    planner = cls(ss.getSpaceInformation())
    ss.setPlanner(planner)
    ss.setup()
    space = ss.getStateSpace()
    assert (
        planner.getProjectionEvaluator().getDimension()
        == space.getDefaultProjection().getDimension()
    )
