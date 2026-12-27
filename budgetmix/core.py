"""Exact rational model of budget-aware demonstration mixture allocation.

Inspired by the abstract of *What Should We Collect Next? Budget-Aware
Data Mixture Allocation for Policy Hill Climbing* (BudgetMix,
arXiv:2612.39999).  Only the abstract was read; nothing here reproduces
the paper's environments, robots, or numbers.  The lab formalises the
mechanism itself in exact ``Fraction`` arithmetic:

- ``T`` tasks, each with a success plateau ``P[t]``, a scale ``K[t]``
  and a target ``target[t]``.  With ``x`` effective demonstrations the
  success rate is the saturating rational curve ``P*x/(x+K)``.
- ``S`` demonstration sources; source ``s`` costs ``cost[s]`` per demo
  and contributes ``benefit[s][t]`` effective demos toward task ``t``
  (transfer; may be zero or negative -- interference).
- A hill-climbing step has a per-step collection budget; the policy
  is only evaluated at step ends.  A surrogate may mispredict the
  benefit matrix, statically or with error decaying as observations
  arrive.

Policies compared: exact DP/enumeration oracle (cheapest mixture
meeting every target, or best mixture under a budget), greedy
marginal-gain-per-cost and marginal-gain (planning with the true or a
surrogate benefit matrix, under capped-ratio or bottleneck utility),
uniform spend / uniform count across sources, and single-source
collection.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product

F = Fraction


@dataclass(frozen=True)
class Instance:
    """One allocation problem.  All quantities are exact Fractions."""

    plateaus: tuple          # P[t] in (0, 1]
    scales: tuple            # K[t] > 0
    targets: tuple           # target[t] > 0
    costs: tuple             # cost[s] positive int
    benefits: tuple          # benefits[s][t] Fraction (may be <= 0)
    base: tuple = ()         # base[t] effective demos already owned

    def __post_init__(self):
        t = len(self.plateaus)
        assert len(self.scales) == len(self.targets) == t
        assert all(len(row) == t for row in self.benefits)
        assert len(self.costs) == len(self.benefits)
        if not self.base:
            object.__setattr__(self, "base", tuple(F(0) for _ in range(t)))
        assert len(self.base) == t

    @property
    def n_tasks(self):
        return len(self.plateaus)

    @property
    def n_sources(self):
        return len(self.costs)

    def with_costs(self, costs):
        return replace(self, costs=tuple(costs))

    def with_benefits(self, benefits):
        return replace(self, benefits=tuple(tuple(r) for r in benefits))

    def with_targets(self, targets):
        return replace(self, targets=tuple(targets))

    def with_base(self, base):
        return replace(self, base=tuple(base))


def main_instance():
    """Canonical 3 tasks x 3 sources instance used across tables.

    Sources: cheap simulation, mid-cost novice, expensive expert.
    Simulation barely transfers to task 3; the expert is the only
    strong source for it.  Targets need effective demos
    x = K*target/(P-target) = (4, 12, 14).
    """
    return Instance(
        plateaus=(F(9, 10), F(4, 5), F(17, 20)),
        scales=(F(2), F(4), F(3)),
        targets=(F(3, 5), F(3, 5), F(7, 10)),
        costs=(1, 3, 6),
        benefits=(
            (F(1), F(1, 2), F(0)),
            (F(1, 2), F(1), F(1, 2)),
            (F(1, 4), F(1, 2), F(2)),
        ),
    )


# ---------------------------------------------------------------- curves

def effective(inst, counts, benefits=None, base=None):
    """Effective demos per task (raw; may be negative under interference)."""
    benefits = inst.benefits if benefits is None else benefits
    base = inst.base if base is None else base
    return tuple(
        base[t] + sum(counts[s] * benefits[s][t] for s in range(inst.n_sources))
        for t in range(inst.n_tasks)
    )


def success_from_x(inst, xs):
    out = []
    for t, x in enumerate(xs):
        x = max(x, F(0))
        out.append(inst.plateaus[t] * x / (x + inst.scales[t]))
    return tuple(out)


def success(inst, counts, benefits=None, base=None):
    return success_from_x(inst, effective(inst, counts, benefits, base))


def ratios(inst, counts, benefits=None, base=None):
    s = success(inst, counts, benefits, base)
    return tuple(s[t] / inst.targets[t] for t in range(inst.n_tasks))


def min_ratio(inst, counts, benefits=None, base=None):
    return min(ratios(inst, counts, benefits, base))


def capped_utility(inst, counts, benefits=None, base=None):
    """Sum of per-task target ratios capped at 1 (no overshoot reward)."""
    return sum(min(r, F(1)) for r in ratios(inst, counts, benefits, base))


def uncapped_utility(inst, counts, benefits=None, base=None):
    return sum(ratios(inst, counts, benefits, base))


def sum_success(inst, counts, benefits=None, base=None):
    return sum(success(inst, counts, benefits, base))


UTILITIES = {
    "capped": capped_utility,
    "min_ratio": min_ratio,
    "uncapped": uncapped_utility,
    "sum": sum_success,
}


def required_x(inst, ratio=F(1)):
    """Effective demos needed per task for success = ratio*target.

    Returns None for a task whose plateau cannot reach the goal.
    """
    out = []
    for t in range(inst.n_tasks):
        goal = ratio * inst.targets[t]
        if goal >= inst.plateaus[t]:
            out.append(None)
        else:
            out.append(inst.scales[t] * goal / (inst.plateaus[t] - goal))
    return tuple(out)


def total_cost(inst, counts):
    return sum(n * c for n, c in zip(counts, inst.costs))


def meets(inst, counts, ratio=F(1)):
    return min_ratio(inst, counts) >= ratio


# ---------------------------------------------------------------- oracle

def _count_vectors(inst, max_cost):
    ranges = [range(max_cost // c + 1) for c in inst.costs]
    for counts in product(*ranges):
        if total_cost(inst, counts) <= max_cost:
            yield counts


def dp_min_cost(inst, ratio=F(1), max_cost=400):
    """Cheapest mixture meeting every target*ratio, exact enumeration.

    Returns (cost, counts) or None if infeasible within max_cost.
    Ties: higher min-ratio, then lexicographically smaller counts.
    """
    if any(x is None for x in required_x(inst, ratio)):
        # A goal at/above a plateau is unreachable at any finite cost.
        return None
    # Search by increasing total cost; stop at the first feasible cost.
    for c in range(max_cost + 1):
        best = None
        for counts in _vectors_exact_cost(inst, c):
            r = min_ratio(inst, counts)
            if r < ratio:
                continue
            key = (-r, counts)
            if best is None or key < best[0]:
                best = (key, counts)
        if best is not None:
            return c, best[1]
    return None


def _vectors_exact_cost(inst, cost):
    """All count vectors whose total cost is exactly ``cost``."""
    def rec(s, left, prefix):
        if s == inst.n_sources - 1:
            c = inst.costs[s]
            if left % c == 0:
                yield tuple(prefix + [left // c])
            return
        c = inst.costs[s]
        for n in range(left // c + 1):
            yield from rec(s + 1, left - n * c, prefix + [n])
    yield from rec(0, cost, [])


def dp_best(inst, budget, objective="capped", start=None, benefits=None):
    """Best added mixture within budget added on top of ``start`` counts.

    Objective is evaluated on start+added with the true benefits unless
    ``benefits`` (a surrogate) is given for planning.  Returns
    (value, added_counts, spent).  Ties: less spent, then lexicographic.
    """
    start = tuple(0 for _ in range(inst.n_sources)) if start is None else start
    util = UTILITIES[objective]
    best = None
    for added in _count_vectors(inst, budget):
        counts = tuple(start[s] + added[s] for s in range(inst.n_sources))
        v = util(inst, counts, benefits=benefits)
        spent = total_cost(inst, added)
        key = (-v, spent, added)
        if best is None or key < best[0]:
            best = (key, v, added, spent)
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- greedy

def _greedy_pick(inst, counts, plan_benefits, utility, per_cost, budget_left):
    util = UTILITIES[utility]
    cur = util(inst, counts, benefits=plan_benefits)
    best = None
    for s in range(inst.n_sources):
        if inst.costs[s] > budget_left:
            continue
        nxt = list(counts)
        nxt[s] += 1
        gain = util(inst, tuple(nxt), benefits=plan_benefits) - cur
        score = gain / inst.costs[s] if per_cost else gain
        key = (score, gain, -s)
        if best is None or key > best[0]:
            best = (key, s, gain)
    return best  # (key, source, gain) or None if nothing affordable


def greedy_to_target(inst, per_cost=True, utility="capped",
                     plan_benefits=None, ratio=F(1), max_cost=2000,
                     start=None):
    """Buy one demo at a time by planned marginal gain until targets met.

    Stopping is judged on the TRUE success rates (evaluation), while
    choices use ``plan_benefits`` (the surrogate; default true).
    Returns (spent, counts, reached).  Stops early if every planned
    gain is <= 0 (surrogate sees no value) -- reported as not reached.
    """
    counts = list(start) if start is not None else [0] * inst.n_sources
    spent = 0
    while min_ratio(inst, tuple(counts)) < ratio and spent < max_cost:
        pick = _greedy_pick(inst, tuple(counts), plan_benefits, utility,
                            per_cost, max_cost - spent)
        if pick is None or pick[2] <= 0:
            break
        s = pick[1]
        counts[s] += 1
        spent += inst.costs[s]
    counts = tuple(counts)
    return spent, counts, min_ratio(inst, counts) >= ratio


def greedy_budget(inst, budget, per_cost=True, utility="capped",
                  plan_benefits=None, start=None):
    """Greedy purchases within a total budget. Returns (counts, spent)."""
    counts = list(start) if start is not None else [0] * inst.n_sources
    spent = 0
    while True:
        pick = _greedy_pick(inst, tuple(counts), plan_benefits, utility,
                            per_cost, budget - spent)
        if pick is None or pick[2] <= 0:
            break
        s = pick[1]
        counts[s] += 1
        spent += inst.costs[s]
    return tuple(counts), spent


def uniform_to_target(inst, mode="spend", ratio=F(1), max_cost=2000):
    """Rotate purchases so cumulative spend (or count) stays balanced."""
    counts = [0] * inst.n_sources
    spent = 0
    while min_ratio(inst, tuple(counts)) < ratio and spent < max_cost:
        if mode == "spend":
            s = min(range(inst.n_sources),
                    key=lambda i: (counts[i] * inst.costs[i], i))
        else:
            s = min(range(inst.n_sources), key=lambda i: (counts[i], i))
        counts[s] += 1
        spent += inst.costs[s]
    counts = tuple(counts)
    return spent, counts, min_ratio(inst, counts) >= ratio


def uniform_budget(inst, budget, mode="spend"):
    counts = [0] * inst.n_sources
    spent = 0
    while True:
        if mode == "spend":
            order = sorted(range(inst.n_sources),
                           key=lambda i: (counts[i] * inst.costs[i], i))
        else:
            order = sorted(range(inst.n_sources),
                           key=lambda i: (counts[i], i))
        bought = False
        for s in order:
            if spent + inst.costs[s] <= budget:
                counts[s] += 1
                spent += inst.costs[s]
                bought = True
                break
        if not bought:
            break
    return tuple(counts), spent


def only_source(inst, s, ratio=F(1), max_count=10000):
    counts = [0] * inst.n_sources
    while min_ratio(inst, tuple(counts)) < ratio and counts[s] < max_count:
        counts[s] += 1
    counts = tuple(counts)
    return total_cost(inst, counts), counts, min_ratio(inst, counts) >= ratio


# ------------------------------------------------------- hill climbing

def scaled_benefits(inst, factors):
    """Surrogate benefit matrix: true benefits times per-source factors."""
    return tuple(
        tuple(inst.benefits[s][t] * factors[s] for t in range(inst.n_tasks))
        for s in range(inst.n_sources)
    )


def hill_climb(inst, step_budget, policy="greedy_batch", max_steps=200,
               surrogate_factors=None, adapt_decay=None, carry=False,
               utility="capped", ratio=F(1)):
    """Simulate hill-climbing steps with a per-step collection budget.

    Policies:
      greedy_batch -- plan the whole step mixture greedily on the
                      surrogate from the step-start counts, commit it,
                      evaluate only at the step end.  The surrogate
                      error is fixed for the whole step.
      greedy_seq   -- re-plan after every demo inside the step; with
                      ``adapt_decay`` the surrogate error also shrinks
                      after every demo (per-demo refit), not only at
                      step ends.
      dp_step      -- exact best step mixture under the surrogate.
      uniform      -- uniform-spend rotation inside the step.

    ``surrogate_factors`` are per-source multiplicative errors at
    step 0.  With ``adapt_decay`` (a Fraction in [0,1)) the error
    factor shrinks toward 1 by that multiplier each step, modelling a
    surrogate refit on observed success rates; without it the error
    is static.  Unspent step budget is lost unless ``carry``.

    Returns dict(spent, counts, steps, reached, leftover_wasted).
    """
    counts = [0] * inst.n_sources
    spent = 0
    wasted = 0
    carry_left = 0
    factors = surrogate_factors or tuple(F(1) for _ in range(inst.n_sources))
    for step in range(max_steps):
        if min_ratio(inst, tuple(counts)) >= ratio:
            return dict(spent=spent, counts=tuple(counts), steps=step,
                        reached=True, leftover_wasted=wasted)
        if adapt_decay is None:
            step_factors = factors
        else:
            shrink = adapt_decay ** step
            step_factors = tuple(1 + (f - 1) * shrink for f in factors)
        plan = scaled_benefits(inst, step_factors)
        budget = step_budget + carry_left
        if policy == "dp_step":
            _, added, step_spent = dp_best(inst, budget, objective=utility,
                                           start=tuple(counts), benefits=plan)
            # Do not buy demos the surrogate values at <= 0 overall.
            if capped_utility(inst, tuple(counts), benefits=plan) >= \
                    UTILITIES[utility](inst, tuple(
                        counts[s] + added[s] for s in range(inst.n_sources)),
                        benefits=plan):
                added = tuple(0 for _ in range(inst.n_sources))
                step_spent = 0
        elif policy == "uniform":
            added_counts, step_spent = _uniform_step(inst, budget, counts)
            added = added_counts
        elif policy == "greedy_batch":
            new_counts, step_spent = greedy_budget(
                inst, budget, utility=utility, plan_benefits=plan,
                start=tuple(counts))
            added = tuple(new_counts[s] - counts[s]
                          for s in range(inst.n_sources))
        elif policy == "greedy_seq":
            # Per-demo refit: the surrogate error shrinks after every
            # single purchase, so a large step budget still adapts.
            work = list(counts)
            step_spent = 0
            bought = 0
            while True:
                if adapt_decay is None:
                    cur_factors = factors
                else:
                    shrink = adapt_decay ** (step + bought)
                    cur_factors = tuple(1 + (f - 1) * shrink
                                        for f in factors)
                pick = _greedy_pick(
                    inst, tuple(work), scaled_benefits(inst, cur_factors),
                    utility, True, budget - step_spent)
                if pick is None or pick[2] <= 0:
                    break
                s = pick[1]
                work[s] += 1
                step_spent += inst.costs[s]
                bought += 1
            added = tuple(work[s] - counts[s]
                          for s in range(inst.n_sources))
        else:
            raise ValueError(policy)
        if step_spent == 0:
            return dict(spent=spent, counts=tuple(counts), steps=step + 1,
                        reached=min_ratio(inst, tuple(counts)) >= ratio,
                        leftover_wasted=wasted)
        for s in range(inst.n_sources):
            counts[s] += added[s]
        spent += step_spent
        leftover = budget - step_spent
        if carry:
            carry_left = leftover
        else:
            wasted += leftover
            carry_left = 0
    return dict(spent=spent, counts=tuple(counts), steps=max_steps,
                reached=min_ratio(inst, tuple(counts)) >= ratio,
                leftover_wasted=wasted)


def _uniform_step(inst, budget, start_counts):
    counts = list(start_counts)
    spent = 0
    while True:
        order = sorted(range(inst.n_sources),
                       key=lambda i: (counts[i] * inst.costs[i], i))
        bought = False
        for s in order:
            if spent + inst.costs[s] <= budget:
                counts[s] += 1
                spent += inst.costs[s]
                bought = True
                break
        if not bought:
            break
    added = tuple(counts[s] - start_counts[s] for s in range(inst.n_sources))
    return added, spent


def greedy_to_observed_target(inst, eps, utility="capped", max_cost=2000):
    """Greedy collection stopping on a biased success evaluation.

    The collector stops when the OBSERVED min ratio
    ``true * (1 + eps)`` reaches 1.  Positive eps (optimistic
    evaluation) stops before the true targets are met; negative eps
    overspends.  Returns (spent, counts, true_min_ratio).
    """
    counts = [0] * inst.n_sources
    spent = 0
    while min_ratio(inst, tuple(counts)) * (1 + eps) < 1 and spent < max_cost:
        pick = _greedy_pick(inst, tuple(counts), None, utility, True,
                            max_cost - spent)
        if pick is None or pick[2] <= 0:
            break
        counts[pick[1]] += 1
        spent += inst.costs[pick[1]]
    counts = tuple(counts)
    return spent, counts, min_ratio(inst, counts)


def decay_maintenance(inst, decay, steps, policy="greedy"):
    """Cost of staying at target while effective data decays.

    Starts exactly at the required effective demos.  Each step the
    effective stock is multiplied by ``decay`` (distribution shift /
    forgetting), then the policy buys back up to every target.
    Returns (total_spent, per_step_spent tuple).
    """
    xs = list(required_x(inst))
    if any(x is None for x in xs):
        raise ValueError("targets unreachable: plateau below target")
    per_step = []
    for _ in range(steps):
        xs = [x * decay for x in xs]
        shifted = inst.with_base(tuple(xs))
        if policy == "greedy":
            spent, counts, _ = greedy_to_target(shifted)
        elif policy == "dp":
            spent, counts = dp_min_cost(shifted, max_cost=400)
        else:
            raise ValueError(policy)
        per_step.append(spent)
        xs = list(effective(shifted, counts))
    return sum(per_step), tuple(per_step)
