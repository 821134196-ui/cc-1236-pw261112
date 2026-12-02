"""Scenarios that exercise the controller against the hostile provider.

* ``late_grant_vs_newer_shrink`` -- the headline case.  An old expand's grant
  lands after a newer shrink; compare WAIT vs ISOLATE for capacity occupation.
* ``timeout_is_not_failure`` -- the client deadline expires; the controller
  keeps reconciling, the effect shows up later and is adopted, no duplicate
  write is issued.
* ``delete_and_recreate`` -- the object is deleted and a new spec is declared
  while the delete outcome is still unknown; the blind delete is refused by
  the provider, the guarded one is authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass

from .controller import Controller, Strategy
from .provider import OpKind, Provider, ProviderConfig


# ---------------------------------------------------------------------------
# measurement helpers
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Trace:
    strategy: Strategy
    final_capacity: int
    peak_capacity: int
    integrated_capacity: int
    excess_capacity: int          # integral of capacity above the newest spec
    quarantine_capacity: int      # integral of capacity held by quarantined resources
    dispatches: int
    quarantined_resources: tuple[str, ...]
    converged_at: int
    journal: tuple[str, ...]

    def render(self, journal: bool = False) -> str:
        lines = [
            f"strategy          : {self.strategy.value}",
            f"final capacity    : {self.final_capacity}",
            f"peak capacity     : {self.peak_capacity}",
            f"integrated        : {self.integrated_capacity} capacity-units",
            f"  excess (over spec)   : {self.excess_capacity}",
            f"  held by quarantine   : {self.quarantine_capacity}",
            f"non-delete ops    : {self.dispatches}",
            f"quarantined kept  : {', '.join(self.quarantined_resources) or '-'}",
            f"converged at      : {'never' if self.converged_at < 0 else 't=' + str(self.converged_at)}",
        ]
        if journal:
            lines.append("")
            lines.extend(self.journal)
        return "\n".join(lines)


class _Meter:
    """Integrate capacity over time, and post hoc attribute it.

    ``excess`` counts capacity above the character's newest desired spec at any
    tick; ``quarantine`` counts capacity sitting on retired incarnations.  The
    latter is the price ISOLATE pays for never writing to a busy resource.
    """

    def __init__(self, provider: Provider, controller: Controller) -> None:
        self._p = provider
        self._c = controller
        self._last_t = provider.now()
        self._last_cap = provider.total_capacity()
        self.peak = self._last_cap
        self.integrated = 0
        self.excess = 0
        self.quarantine = 0

    def tick(self) -> None:
        now = self._p.now()
        span = now - self._last_t
        self.integrated += self._last_cap * span
        desired = sum(
            d.capacity
            for logical, d in self._c.all_desired().items()
            if d.capacity is not None
        )
        self.excess += max(0, self._last_cap - desired) * span
        retired = {n for n, i in self._c.incarnations().items() if i.status == "retired"}
        held = sum(
            self._p.effective(n).capacity
            for n in retired
            if self._p.effective(n) is not None
        )
        self.quarantine += held * span
        self._last_t = now
        self._last_cap = self._p.total_capacity()
        self.peak = max(self.peak, self._last_cap)

    def close(self) -> None:
        self.tick()


def _converged(controller: Controller, provider: Provider, logical: str) -> bool:
    """Desired spec is served by the active incarnation and nothing is unknown."""
    desired = controller.desired(logical)
    inc = controller.incarnation(logical)
    if desired is None or inc is None:
        return False
    observed = provider.effective(inc.name)
    if desired.capacity is None:
        return observed is None and not controller.unknown(logical)
    if observed is None:
        return False
    if observed.generation < desired.generation or observed.capacity != desired.capacity:
        return False
    return not controller.unknown(logical)


def _run_ticks(controller: Controller, meter: _Meter, until: int, logical: str) -> int:
    """Advance one tick at a time; return the start of the final, uninterrupted
    converged run of ``logical``."""
    last_good: int | None = None
    while controller.provider.now() < until:
        controller.provider.advance(1)
        controller.reconcile()
        meter.tick()
        if _converged(controller, controller.provider, logical):
            if last_good is None:
                last_good = controller.provider.now()
        else:
            last_good = None
    return -1 if last_good is None else last_good


# ---------------------------------------------------------------------------
# scenario 1: old expand lands after a newer shrink
# ---------------------------------------------------------------------------


def _late_grant_provider() -> Provider:
    return Provider(
        configs={
            # The expand needs 4 units and reports at t=4.  The shrink applies
            # at t=2 -- before the expand -- and the expand then overwrites
            # the newer generation (last write wins; provider does not order).
            ("EXPAND", 1): ProviderConfig(intended_wait=4, late=0),
            ("SHRINK", 2): ProviderConfig(intended_wait=1, late=0),
            ("DELETE", 2): ProviderConfig(intended_wait=2, late=0),
        },
        default=ProviderConfig(intended_wait=1, late=0),
    )


def late_grant_vs_newer_shrink(strategy: Strategy, *, timeout: int = 5,
                               horizon: int = 12) -> Trace:
    p = _late_grant_provider()
    p.seed_resource("cache", 1, 4)
    c = Controller(p, strategy, timeout=timeout)
    meter = _Meter(p, c)

    # t=0: grow to 10.  Provider will not grant it until t=4.
    c.declare("cache", 10)
    c.reconcile()
    meter.tick()

    # t=1: the expand is still in flight; the user is allowed to ask for less.
    p.advance(1)
    c.declare("cache", 3)
    c.reconcile()
    meter.tick()

    converged_at = _run_ticks(c, meter, horizon, "cache")
    meter.close()

    inc = c.incarnation("cache")
    final = p.effective(inc.name) if inc is not None else None
    quarantined = tuple(
        name for name, i in c.incarnations().items()
        if i.logical == "cache" and i.status == "retired"
    )
    return Trace(
        strategy=strategy,
        final_capacity=0 if final is None else final.capacity,
        peak_capacity=meter.peak,
        integrated_capacity=meter.integrated,
        excess_capacity=meter.excess,
        quarantine_capacity=meter.quarantine,
        dispatches=sum(1 for i in c.intents() if i.kind is not OpKind.DELETE),
        quarantined_resources=quarantined,
        converged_at=converged_at,
        journal=tuple(e.render() for e in c.journal),
    )


# ---------------------------------------------------------------------------
# scenario 2: a timeout is not a failure
# ---------------------------------------------------------------------------


def timeout_is_not_failure(*, client_timeout: int = 2, horizon: int = 10) -> str:
    """Client gives up at t=2; provider applies at t=5 and reports at t=6.

    Expected: at t=2 the intent becomes *unknown*; the controller does not
    resubmit, does not mark the object failed, and keeps reconciling.  At t=5
    the state itself shows the effect, at t=6 the late ack confirms it.
    """
    p = Provider(
        configs={
            ("CREATE", 1): ProviderConfig(intended_wait=5, late=1),
        },
        default=ProviderConfig(intended_wait=1, late=0),
    )
    c = Controller(p, Strategy.WAIT, timeout=client_timeout)
    events: list[str] = []

    c.declare("queue", 7)
    c.reconcile()
    while p.now() < horizon:
        p.advance(1)
        dispatched = c.reconcile()
        if dispatched:
            events.append(f"t={p.now()} DISPATCHED {dispatched} (duplicate!)")
        if p.now() == client_timeout + 1:
            events.append(
                f"t={p.now()} controller still reconciling; unknown={[i.label for i in c.unknown()]}"
            )
        inc = c.incarnation("queue")
        if inc is not None and p.effective(inc.name) is not None:
            events.append(f"t={p.now()} state visible: {p.effective(inc.name)}")
            break
    # keep going so the late ack is collected and reported
    while p.now() < horizon and c.unknown():
        p.advance(1)
        c.reconcile()

    inc = c.incarnation("queue")
    final = p.effective(inc.name) if inc is not None else None
    lines = [
        f"client timeout     : t={client_timeout}",
        f"final effective    : {final}",
        f"duplicate dispatch : {any('DISPATCHED' in e for e in events)}",
        f"unknown at end     : {len(c.unknown())}",
        "",
    ]
    lines.extend(e.render() for e in c.journal)
    lines.append("")
    lines.extend(events)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# scenario 3: delete and recreate, safely, with an unknown in between
# ---------------------------------------------------------------------------


def delete_and_recreate() -> str:
    """Delete, then re-declare while the delete's outcome is unknown.

    The provider needs 5 units for the delete; the client's deadline is 2, so at
    t=3 the controller knows only that it does not know.  It must:

    * not delete again blindly (provider would refuse: no expected identity),
    * not write over the same resource while the delete is unresolved,
    * create a fresh incarnation for the newly declared spec and quarantine
      the old one until its outcome is known.
    """
    p = Provider(
        configs={
            ("DELETE", 1): ProviderConfig(intended_wait=5, late=0),
            ("EXPAND", 2): ProviderConfig(intended_wait=1, late=0),
        },
        default=ProviderConfig(intended_wait=1, late=0),
    )
    p.seed_resource("index", 1, 4)   # pre-existing state, adopted at g1
    c = Controller(p, Strategy.ISOLATE, timeout=2)

    c.declare("index", None)          # delete the object
    c.reconcile()
    p.advance(3)                      # delete now unknown (deadline was t=2)
    c.reconcile()
    c.declare("index", 6)             # recreate with a bigger spec
    c.reconcile()
    # let the unknown delete and the fresh create resolve
    for _ in range(12):
        p.advance(1)
        c.reconcile()

    lines = ["timeline", ""]
    lines.extend(e.render() for e in c.journal)
    lines.append("")
    lines.append(f"desired            : {c.describe()}")
    lines.append(f"provider resources : {p.snapshot()[1]}")
    lines.append(f"provider epoch     : {p.epoch()}")
    lines.append(f"stale acks seen    : {sum(1 for e in c.journal if e.kind == 'stale')}")
    rejections = [i for i in c.intents() if i.ack is not None and i.ack.verdict is not None and i.ack.verdict.value == 'BENIGN']
    lines.append(f"refused intents    : {[(i.label, i.ack.reason) for i in rejections]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main() -> None:
    wait = late_grant_vs_newer_shrink(Strategy.WAIT)
    isolate = late_grant_vs_newer_shrink(Strategy.ISOLATE)
    print("== scenario: old expand lands after newer shrink ==")
    print(wait.render(journal=True))
    print()
    print(isolate.render(journal=True))
    print()
    print("comparison")
    print(f"  final capacity          wait={wait.final_capacity:<4} isolate={isolate.final_capacity}")
    print(f"  peak capacity           wait={wait.peak_capacity:<4} isolate={isolate.peak_capacity}")
    print(f"  integrated capacity     wait={wait.integrated_capacity:<4} isolate={isolate.integrated_capacity}")
    print(f"    excess over newest spec wait={wait.excess_capacity:<4} isolate={isolate.excess_capacity}")
    print(f"    held by quarantine      wait={wait.quarantine_capacity:<4} isolate={isolate.quarantine_capacity}")
    print(f"  converged at            wait={wait.converged_at:<4} isolate={isolate.converged_at}")
    print()
    print("== scenario: timeout is not failure ==")
    print(timeout_is_not_failure())
    print()
    print("== scenario: delete and recreate across an unknown delete ==")
    print(delete_and_recreate())


if __name__ == "__main__":
    main()
