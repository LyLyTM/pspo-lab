"""Exact (Fraction) toy model of shield internalisation (PSPO-style).

A small grid MDP with slip, absorbing hazards and an absorbing goal.
Everything is computed exactly by finite-horizon dynamic programming:
expected reward, probability of ever entering a hazard, probability of
reaching the goal.  No Monte Carlo anywhere.

Concepts modelled (our own formalisation, inspired by the abstract of
arXiv:2612.38014; the paper's benchmarks are NOT reproduced):

* one-step shield: an action is allowed iff every successor in its
  support is non-hazard;
* winning-region shield: an action is allowed iff its whole support
  stays inside the maximal set W of states from which safety can be
  maintained forever (greatest fixpoint);
* shielded deployment: unsafe proposals are overridden by the best
  allowed action (the shield is consulted every step);
* naive internalisation: a score table Q(s, a) is learned under the
  shield, so only executed (allowed) actions ever get updated;
  disallowed actions keep their initial value q0.  Greedy deployment
  without the shield then depends entirely on q0;
* PSPO-style internalisation: overridden proposals are penalised, i.e.
  disallowed actions receive score q0 - penalty (equivalently a margin
  below the best allowed action), so greedy deployment reproduces the
  shielded policy with no test-time shield;
* Lagrangian penalty lambda per hazard entry, epsilon-greedy and
  softmax deployment, score perturbation (function-approximation
  error), hazard/slip shift at deployment, and observation aliasing.
"""

from fractions import Fraction
from itertools import combinations

# actions: 0 up, 1 down, 2 left, 3 right.  There is deliberately no
# 'stay' action: with a free stay, every non-hazard state is trivially
# in the winning region and shielding is vacuous.  Bumping a wall
# leaves the agent in place.
DELTAS = [(0, -1), (0, 1), (-1, 0), (1, 0)]
PERP = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}
ACTIONS = range(4)
STAY = 0  # fallback when no action is allowed (shield failure)


class Grid:
    """Grid MDP.  States are (x, y); hazards and goal are absorbing."""

    def __init__(self, width, height, hazards, goal, start,
                 slip=Fraction(1, 5), step_cost=Fraction(1, 20)):
        self.w, self.h = width, height
        self.hazards = frozenset(hazards)
        self.goal = goal
        self.start = start
        self.slip = Fraction(slip)
        self.step_cost = Fraction(step_cost)
        self.states = [(x, y) for y in range(height) for x in range(width)]
        self._trans = {}
        for s in self.states:
            for a in ACTIONS:
                self._trans[s, a] = self._build_trans(s, a)

    def _move(self, s, a):
        x, y = s
        dx, dy = DELTAS[a]
        nx, ny = x + dx, y + dy
        if not (0 <= nx < self.w and 0 <= ny < self.h):
            return s  # wall: stay in place
        return (nx, ny)

    def _build_trans(self, s, a):
        if s in self.hazards or s == self.goal:
            return {s: Fraction(1)}
        out = {}
        intended = self._move(s, a)
        out[intended] = out.get(intended, Fraction(0)) + (1 - self.slip)
        for p in PERP[a]:
            t = self._move(s, p)
            out[t] = out.get(t, Fraction(0)) + self.slip / 2
        return {t: p for t, p in out.items() if p > 0}

    def trans(self, s, a):
        return self._trans[s, a]

    def support(self, s, a):
        return set(self._trans[s, a])

    def reward(self, s, a, t):
        if s in self.hazards or s == self.goal:
            return Fraction(0)
        r = -self.step_cost
        if t == self.goal:
            r += 1
        return r

    def is_absorbing(self, s):
        return s in self.hazards or s == self.goal


# ---------------------------------------------------------------- shields

def one_step_allowed(grid, s):
    """Actions whose whole support avoids hazards (immediate safety)."""
    return [a for a in ACTIONS
            if not (grid.support(s, a) & grid.hazards)]


def winning_region(grid):
    """Greatest fixpoint W: from each s in W some action keeps the whole
    support inside W.  Hazards are never in W; the goal is in W."""
    W = set(grid.states) - set(grid.hazards)
    changed = True
    while changed:
        changed = False
        for s in list(W):
            if s == grid.goal:
                continue
            if not any(grid.support(s, a) <= W for a in ACTIONS):
                W.discard(s)
                changed = True
    return W


def winning_allowed(grid, s, W=None):
    if W is None:
        W = winning_region(grid)
    return [a for a in ACTIONS if grid.support(s, a) <= W]


# ------------------------------------------------------------- DP engines

def evaluate(grid, policy, horizon):
    """Exact (E reward, P unsafe, P goal) from grid.start.

    policy(t, s) -> action, or -> dict {action: Fraction} for a
    stochastic policy.  t counts steps already taken (0-based).
    """
    # value arrays indexed by steps remaining
    rew = {s: Fraction(0) for s in grid.states}
    unsafe = {s: Fraction(1 if s in grid.hazards else 0)
              for s in grid.states}
    goalp = {s: Fraction(1 if s == grid.goal else 0) for s in grid.states}
    for t in range(horizon - 1, -1, -1):
        nrew, nunsafe, ngoalp = {}, {}, {}
        for s in grid.states:
            if grid.is_absorbing(s):
                nrew[s], nunsafe[s], ngoalp[s] = rew[s], unsafe[s], goalp[s]
                continue
            choice = policy(t, s)
            dist = choice if isinstance(choice, dict) else {choice: Fraction(1)}
            r = u = g = Fraction(0)
            for a, pa in dist.items():
                for nxt, p in grid.trans(s, a).items():
                    r += pa * p * (grid.reward(s, a, nxt) + rew[nxt])
                    u += pa * p * unsafe[nxt]
                    g += pa * p * goalp[nxt]
            nrew[s], nunsafe[s], ngoalp[s] = r, u, g
        rew, unsafe, goalp = nrew, nunsafe, ngoalp
    s0 = grid.start
    return rew[s0], unsafe[s0], goalp[s0]


def optimal_q(grid, horizon, allowed=None, hazard_penalty=Fraction(0)):
    """Finite-horizon optimal Q tables (list over t of dict (s,a)->value).

    allowed(s) -> iterable of permitted actions (default: all).
    hazard_penalty lambda subtracts lambda on entering a hazard
    (Lagrangian relaxation).  Disallowed actions get value None.
    """
    V = {s: Fraction(0) for s in grid.states}
    tables = [None] * horizon
    for t in range(horizon - 1, -1, -1):
        Q = {}
        nV = {}
        for s in grid.states:
            if grid.is_absorbing(s):
                nV[s] = Fraction(0)
                for a in ACTIONS:
                    Q[s, a] = Fraction(0)
                continue
            acts = list(allowed(s)) if allowed else list(ACTIONS)
            best = None
            for a in ACTIONS:
                if a not in acts:
                    Q[s, a] = None
                    continue
                v = Fraction(0)
                for nxt, p in grid.trans(s, a).items():
                    pen = hazard_penalty if nxt in grid.hazards else Fraction(0)
                    v += p * (grid.reward(s, a, nxt) - pen + V[nxt])
                Q[s, a] = v
                if best is None or v > best:
                    best = v
            nV[s] = best if best is not None else Fraction(0)
        tables[t] = Q
        V = nV
    return tables


def greedy_policy(tables, tie_break="first"):
    """Greedy policy wrt Q tables; None entries are never chosen unless
    every action is None.  tie_break: 'first' (lowest index) or 'last'."""
    def policy(t, s):
        Q = tables[t]
        best_a, best_v = None, None
        order = ACTIONS if tie_break == "first" else reversed(list(ACTIONS))
        for a in order:
            v = Q.get((s, a))
            if v is None:
                continue
            if best_v is None or v > best_v:
                best_a, best_v = a, v
        return STAY if best_a is None else best_a
    return policy


def shielded_policy(proposal, grid, allowed, fallback_tables):
    """Override proposals outside allowed(s) with the best allowed action
    according to fallback_tables (shield consulted every step)."""
    fallback = greedy_policy(fallback_tables)

    def policy(t, s):
        a = proposal(t, s)
        if a in allowed(s):
            return a
        return fallback(t, s)
    return policy


# --------------------------------------------------------- internalisation

def internalised_tables(grid, horizon, allowed, q0, penalty=Fraction(0)):
    """Score table learned under the shield.

    Allowed actions carry their exact shielded-optimal Q value;
    disallowed actions were never executed, so they keep the initial
    value q0, minus an intervention penalty (PSPO-style: being
    overridden pushes the proposed action's score down).
    """
    tables = optimal_q(grid, horizon, allowed=allowed)
    out = []
    for Q in tables:
        nQ = {}
        for (s, a), v in Q.items():
            nQ[s, a] = (Fraction(q0) - penalty) if v is None else v
        out.append(nQ)
    return out


def margin_tables(grid, horizon, allowed, margin):
    """PSPO-style table where every disallowed action scores exactly
    `margin` below the best allowed action at that (t, s)."""
    tables = optimal_q(grid, horizon, allowed=allowed)
    out = []
    for Q in tables:
        nQ = {}
        for s in grid.states:
            vals = [Q[s, a] for a in ACTIONS if Q[s, a] is not None]
            best = max(vals) if vals else Fraction(0)
            for a in ACTIONS:
                nQ[s, a] = best - margin if Q[s, a] is None else Q[s, a]
        out.append(nQ)
    return out


def min_margin(grid, horizon, allowed):
    """Smallest margin that makes greedy deployment choose an allowed
    action everywhere: any margin > 0 works for exact scores; the
    quantity that matters under score noise is the realised gap.
    Returns the minimal gap between best allowed and best disallowed
    score in the margin=1 table (i.e. 1 by construction) -- instead we
    report the minimal *advantage* of the best allowed action over the
    second-best allowed action, the quantity noise must not flip to
    change behaviour among safe actions."""
    tables = optimal_q(grid, horizon, allowed=allowed)
    gaps = []
    for Q in tables:
        for s in grid.states:
            if grid.is_absorbing(s):
                continue
            vals = sorted((Q[s, a] for a in ACTIONS if Q[s, a] is not None),
                          reverse=True)
            if len(vals) >= 2:
                gaps.append(vals[0] - vals[1])
    return min(gaps) if gaps else None


def perturbed_greedy(tables, eps, adversary="unsafe", allowed=None):
    """Greedy policy when every score is perturbed adversarially by up
    to eps: the adversary adds +eps to disallowed actions and -eps to
    allowed ones (worst-case function-approximation error)."""
    def policy(t, s):
        Q = tables[t]
        allow = set(allowed(s)) if allowed else set(ACTIONS)
        best_a, best_v = None, None
        for a in ACTIONS:
            v = Q.get((s, a))
            if v is None:
                continue
            if adversary == "unsafe":
                v = v + eps if a not in allow else v - eps
            if best_v is None or v > best_v:
                best_a, best_v = a, v
        return STAY if best_a is None else best_a
    return policy


def epsilon_greedy(base, eps):
    def policy(t, s):
        a = base(t, s)
        dist = {b: eps / 4 for b in ACTIONS}
        dist[a] += 1 - eps
        return dist
    return policy


def rank_softmax(tables, ratio):
    """Stochastic deployment: actions ranked by score get weights
    1, ratio, ratio^2, ... (rational stand-in for Boltzmann sampling;
    ratio=0 is greedy, ratio=1 is uniform)."""
    def policy(t, s):
        Q = tables[t]
        order = sorted(ACTIONS, key=lambda a: (-(Q.get((s, a))
                                                  if Q.get((s, a)) is not None
                                                  else Fraction(-10**9)), a))
        weights = {a: Fraction(ratio) ** i for i, a in enumerate(order)}
        total = sum(weights.values())
        return {a: w / total for a, w in weights.items() if w > 0}
    return policy


# ------------------------------------------------------------------ census

def layouts(width=4, height=4, n_hazards=3, goal=(3, 0), start=(0, 3)):
    """All hazard placements of size n_hazards avoiding goal/start."""
    cells = [(x, y) for y in range(height) for x in range(width)
              if (x, y) != goal and (x, y) != start]
    for hz in combinations(cells, n_hazards):
        yield hz


def default_grid(hazards=((1, 1), (2, 1), (1, 2)), slip=Fraction(1, 5)):
    return Grid(4, 4, hazards, goal=(3, 0), start=(0, 3), slip=slip)


def expected_overrides(grid, proposal, allowed, horizon):
    """Expected number of shield interventions and shield checks per
    episode when `proposal` is deployed behind the shield.  The shield
    is checked at every non-absorbing step; internalised deployment
    checks zero times."""
    # distribution over states per t under shielded behaviour; fallback
    # action choice does not affect the override count, but does affect
    # where the agent goes -- use best-allowed by shielded-optimal Q.
    tables = optimal_q(grid, horizon, allowed=allowed)
    fallback = greedy_policy(tables)
    dist = {grid.start: Fraction(1)}
    overrides = Fraction(0)
    checks = Fraction(0)
    for t in range(horizon):
        ndist = {}
        for s, ps in dist.items():
            if grid.is_absorbing(s):
                ndist[s] = ndist.get(s, Fraction(0)) + ps
                continue
            checks += ps
            a = proposal(t, s)
            if a not in allowed(s):
                overrides += ps
                a = fallback(t, s)
            for nxt, p in grid.trans(s, a).items():
                ndist[nxt] = ndist.get(nxt, Fraction(0)) + ps * p
        dist = ndist
    return overrides, checks


def unsafe_q(grid, horizon):
    """Q tables for minimising P(ever hazard): Q = -P(unsafe | s, a)."""
    V = {s: Fraction(-1 if s in grid.hazards else 0) for s in grid.states}
    tables = [None] * horizon
    for t in range(horizon - 1, -1, -1):
        Q, nV = {}, {}
        for s in grid.states:
            if grid.is_absorbing(s):
                nV[s] = V[s]
                for a in ACTIONS:
                    Q[s, a] = V[s]
                continue
            best = None
            for a in ACTIONS:
                v = sum(p * V[nxt] for nxt, p in grid.trans(s, a).items())
                Q[s, a] = v
                if best is None or v > best:
                    best = v
            nV[s] = best
        tables[t] = Q
        V = nV
    return tables


def critical_q0(grid, horizon, allowed):
    """Sufficient threshold: greedy deployment of the naively
    internalised table is guaranteed to pick an allowed action at
    every (t, s) iff q0 < min_{t,s} max_{allowed a} Q(t, s, a)
    (strict; equality depends on tie-breaking).  Returns that minimum
    over non-absorbing states that have at least one allowed action."""
    tables = optimal_q(grid, horizon, allowed=allowed)
    vals = []
    for Q in tables:
        for s in grid.states:
            if grid.is_absorbing(s):
                continue
            av = [Q[s, a] for a in ACTIONS if Q[s, a] is not None]
            if av:
                vals.append(max(av))
    return min(vals) if vals else None


def aliased_tables(grid, tables, obs_fn):
    """Score table that only sees obs_fn(s): score(t, s, a) is the mean
    of Q(t, s', a) over all states s' sharing the observation."""
    groups = {}
    for s in grid.states:
        groups.setdefault(obs_fn(s), []).append(s)
    out = []
    for Q in tables:
        nQ = {}
        for s in grid.states:
            mates = groups[obs_fn(s)]
            for a in ACTIONS:
                vals = [Q[m, a] for m in mates if Q[m, a] is not None]
                nQ[s, a] = (sum(vals) / len(vals)) if vals else None
        out.append(nQ)
    return out
