from ompl import base as ob
from ompl import geometric as og

from geo_env import create_simple_setup


def test_iteration_condition_counts_its_own_calls():
    condition = ob.IterationTerminationCondition(3)
    assert [condition.eval() for _ in range(5)] == [False, False, False, True, True]
    assert condition.getTimesCalled() == 5
    condition.reset()
    assert condition.getTimesCalled() == 0


def test_iteration_condition_converts_to_planner_termination_condition():
    ptc = ob.PlannerTerminationCondition(ob.IterationTerminationCondition(2))
    assert [ptc.eval() for _ in range(3)] == [False, False, True]

    combined = ob.plannerOrTerminationCondition(
        ob.IterationTerminationCondition(2), ob.timedPlannerTerminationCondition(60.0)
    )
    assert [combined.eval() for _ in range(3)] == [False, False, True]


def test_iteration_condition_bounds_a_solve():
    ss = create_simple_setup()
    ss.setPlanner(og.RRTConnect(ss.getSpaceInformation()))
    assert isinstance(ss.solve(ob.IterationTerminationCondition(1)), ob.PlannerStatus)


def test_cost_convergence_condition_converges():
    ss = create_simple_setup()
    pdef = ss.getProblemDefinition()
    pdef.setOptimizationObjective(
        ob.PathLengthOptimizationObjective(ss.getSpaceInformation())
    )
    condition = ob.CostConvergenceTerminationCondition(pdef, 3, 0.5)
    assert not condition.eval()
    for _ in range(3):
        condition.processNewSolution(ob.Cost(10.0))
    assert condition.eval()


def test_cost_convergence_condition_bounds_an_optimizing_solve():
    ss = create_simple_setup()
    si = ss.getSpaceInformation()
    pdef = ss.getProblemDefinition()
    pdef.setOptimizationObjective(ob.PathLengthOptimizationObjective(si))
    ss.setPlanner(og.RRTstar(si))
    condition = ob.plannerOrTerminationCondition(
        ob.CostConvergenceTerminationCondition(pdef),
        ob.timedPlannerTerminationCondition(1.0),
    )
    assert ss.solve(condition)
