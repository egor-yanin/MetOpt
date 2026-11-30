"""
Гибридный метод оптимизации: алгоритм искусственной пчелиной колонии + Нелдер–Мид, вариант № 11.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))

Правила:
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=40,
    scout_limit=100,
    local_share=0.2,
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


# ------------------------------------------------------------- компоненты гибрида
def _neighbor(rng, sources, source_index, lo, hi):
    """Create an ABC candidate by changing one coordinate of a source."""
    candidate = sources[source_index].copy()
    coordinate = int(rng.integers(candidate.size))
    if len(sources) > 1:
        other_index = int(rng.integers(len(sources) - 1))
        if other_index >= source_index:
            other_index += 1
        difference = candidate[coordinate] - sources[other_index, coordinate]
    else:
        difference = hi[coordinate] - lo[coordinate]
    candidate[coordinate] += rng.uniform(-1.0, 1.0) * difference
    return np.clip(candidate, lo, hi)


def global_stage(B: Budget, rng, budget, pop_size, scout_limit, **_):
    stop = min(B.nfe + max(0, int(budget)), B.max_nfe)
    if B.nfe >= stop:
        return

    B.stage("ABC — глобальный поиск")
    source_count = min(max(1, int(pop_size)), stop - B.nfe)
    sources = rng.uniform(B.lo, B.hi, size=(source_count, B.lo.size))
    values = np.empty(source_count, dtype=float)
    trials = np.zeros(source_count, dtype=int)
    for i, source in enumerate(sources):
        values[i] = B.eval(source)

    B.snap("старт ABC", sources)
    abandon_limit = max(1, int(scout_limit))

    while B.nfe < stop:
        for i in range(source_count):
            if B.nfe >= stop:
                break
            candidate = _neighbor(rng, sources, i, B.lo, B.hi)
            value = B.eval(candidate)
            if value < values[i]:
                sources[i], values[i], trials[i] = candidate, value, 0
            else:
                trials[i] += 1

        if B.nfe >= stop:
            break

        order = np.argsort(values, kind="stable")
        rank_weights = np.empty(source_count, dtype=float)
        rank_weights[order] = np.arange(source_count, 0, -1, dtype=float)
        sorted_values = values[order]
        start = 0
        while start < source_count:
            end = start + 1
            while end < source_count and sorted_values[end] == sorted_values[start]:
                end += 1
            if end - start > 1:
                tied_sources = order[start:end]
                rank_weights[tied_sources] = np.mean(rank_weights[tied_sources])
            start = end
        probabilities = rank_weights / rank_weights.sum()
        for _ in range(source_count):
            if B.nfe >= stop:
                break
            i = int(rng.choice(source_count, p=probabilities))
            candidate = _neighbor(rng, sources, i, B.lo, B.hi)
            value = B.eval(candidate)
            if value < values[i]:
                sources[i], values[i], trials[i] = candidate, value, 0
            else:
                trials[i] += 1

        if B.nfe < stop:
            scout = int(np.argmax(trials))
            if trials[scout] >= abandon_limit:
                candidate = rng.uniform(B.lo, B.hi)
                value = B.eval(candidate)
                sources[scout], values[scout], trials[scout] = candidate, value, 0

    B.snap("конец ABC", sources)


def local_stage(B: Budget, rng, budget, **_):
    del rng
    if budget <= 0 or B.best_x is None:
        return

    stop = min(B.nfe + int(budget), B.max_nfe)
    if B.nfe >= stop:
        return
    B.stage("Нелдер–Мид — уточнение лидера")

    best = B.best_x.copy()
    dimension = best.size
    simplex = [best]
    values = [B.best_f]
    step = 0.05 * (B.hi - B.lo)
    for j in range(dimension):
        if B.nfe >= stop:
            break
        vertex = best.copy()
        direction = 1.0 if best[j] + step[j] <= B.hi[j] else -1.0
        vertex[j] += direction * step[j]
        vertex = B.clip(vertex)
        simplex.append(vertex)
        values.append(B.eval(vertex))

    if len(simplex) != dimension + 1:
        B.snap("симплекс Нелдера–Мида", simplex)
        return

    simplex = np.asarray(simplex, dtype=float)
    values = np.asarray(values, dtype=float)
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    x_tol = 1e-10 * max(1.0, float(np.max(B.hi - B.lo)))

    while B.nfe < stop:
        order = np.argsort(values, kind="stable")
        simplex, values = simplex[order], values[order]
        if (np.max(np.linalg.norm(simplex[1:] - simplex[0], axis=1)) <= x_tol
                and np.isfinite(values).all()
                and np.ptp(values) <= 1e-12 * max(1.0, abs(values[0]))):
            break

        centroid = np.mean(simplex[:-1], axis=0)
        reflected = B.clip(centroid + alpha * (centroid - simplex[-1]))
        reflected_value = B.eval(reflected)
        if reflected_value < values[0]:
            if B.nfe >= stop:
                simplex[-1], values[-1] = reflected, reflected_value
                break
            expanded = B.clip(centroid + gamma * (reflected - centroid))
            expanded_value = B.eval(expanded)
            if expanded_value < reflected_value:
                simplex[-1], values[-1] = expanded, expanded_value
            else:
                simplex[-1], values[-1] = reflected, reflected_value
        elif reflected_value < values[-2]:
            simplex[-1], values[-1] = reflected, reflected_value
        elif reflected_value < values[-1]:
            if B.nfe >= stop:
                simplex[-1], values[-1] = reflected, reflected_value
                break
            contracted = B.clip(centroid + rho * (reflected - centroid))
            contracted_value = B.eval(contracted)
            if contracted_value <= reflected_value:
                simplex[-1], values[-1] = contracted, contracted_value
            else:
                order = np.argsort(values, kind="stable")
                simplex, values = simplex[order], values[order]
                for i in range(1, dimension + 1):
                    if B.nfe >= stop:
                        break
                    simplex[i] = B.clip(simplex[0] + sigma * (simplex[i] - simplex[0]))
                    values[i] = B.eval(simplex[i])
        else:
            if B.nfe >= stop:
                break
            contracted = B.clip(centroid + rho * (simplex[-1] - centroid))
            contracted_value = B.eval(contracted)
            if contracted_value < values[-1]:
                simplex[-1], values[-1] = contracted, contracted_value
            else:
                order = np.argsort(values, kind="stable")
                simplex, values = simplex[order], values[order]
                for i in range(1, dimension + 1):
                    if B.nfe >= stop:
                        break
                    simplex[i] = B.clip(simplex[0] + sigma * (simplex[i] - simplex[0]))
                    values[i] = B.eval(simplex[i])

    B.snap("конец Нелдера–Мида", simplex)


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    local_share = float(np.clip(p["local_share"], 0.0, 1.0))
    n_local = int(max_nfe * local_share)
    global_stage(B, rng, max_nfe - n_local, **p)
    local_stage(B, rng, B.left, **p)
    return B.result()
