"""Declarative controller over the simulated provider.

Rules the controller enforces (these are the point of the exercise):

* **A timeout is an unknown outcome, never a failure.**  When the deadline of a
  submitted operation passes without a report, the intent is marked ``unknown``
  and left alone.  The controller keeps reconciling; a report may arrive much
  later and is honoured.  No duplicate operation is issued, no "failed" op is
  retried, and no irreversible operation is issued to "clean up" an unknown.
* **Observed state is the only truth.**  Desired capacity is compared with the
  provider's *effective* ``(generation, capacity)``, not with whatever the
  controller last asked for.  If an old expand lands after a newer shrink and
  rolls the effective generation backwards, the next reconcile sees the rollback
  and re-asserts the desired generation.
* **Declaration is always accepted.**  ``declare`` may lower capacity while an
  older request is still unresolved.  How it is acted on depends on strategy:

  - ``WAIT``    keep using the same physical resource.  Corrections on a
                resource whose earlier request is still unknown are allowed
                (and a late effect is detected by the generation check).
                Capacity occupation stays low; the resource can transiently
                serve the *old* capacity.
  - ``ISOLATE`` never write to a physical resource that still has an
                unresolved request.  A new desired generation gets a **fresh
                incarnation** and the old one is *quarantined* (kept, not
                deleted) until its outcome is known.  The new resource always
                matches the newest spec immediately, at the price of keeping
                both alive.

* **No irreversible operation while its predecessor is unknown.**  Deletes
  (and cleanup of quarantined incarnations) are only dispatched when every
  earlier intent on that incarnation has resolved.  They always pass the
  identity the controller currently observes; the provider refuses a delete
  whose expected identity does not match.  A rejected delete is a benign ack
  and is retried against fresh state, never blindly and never against a guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .provider import Ack, AckKind, Op, OpKind, Provider, ResourceState


class Strategy(str, Enum):
    WAIT = "wait"
    ISOLATE = "isolate"


@dataclass(frozen=True)
class Desired:
    """The user-declared spec for one logical object.

    ``capacity is None`` means "delete this object".
    """

    generation: int
    capacity: int | None

    def render(self) -> str:
        return "absent" if self.capacity is None else f"capacity={self.capacity}"


@dataclass
class Incarnation:
    """A physical resource created for a logical object."""

    logical: str
    name: str
    generation: int
    status: str = "active"    # active | retired | removed


@dataclass
class Intent:
    """One submitted operation and the controller's knowledge about it."""

    logical: str
    incarnation: str
    generation: int
    kind: OpKind
    target: int | None
    op: Op
    deadline: int
    status: str = "pending"    # pending | unknown | resolved
    ack: Ack | None = None

    @property
    def label(self) -> str:
        cap = "" if self.target is None else f" target={self.target}"
        return f"{self.kind.value}(g{self.generation}{cap}) on {self.incarnation}"


@dataclass(frozen=True)
class Event:
    time: int
    kind: str
    text: str

    def render(self) -> str:
        return f"t={self.time:<3} {self.kind:<9} {self.text}"


class Controller:
    def __init__(
        self,
        provider: Provider,
        strategy: Strategy = Strategy.WAIT,
        timeout: int | Mapping[OpKind, int] = 5,
        reassert_after: int | None = None,
    ) -> None:
        """``reassert_after`` replaces the dangerous "retry after timeout" with a
        safe "re-assert after timeout": once an *idempotent*, absolute-capacity
        intent has been unknown for that many ticks, the controller issues a new
        absolute request for the current desired capacity.  CREATE and DELETE are
        never re-asserted (they are not safely repeatable against this provider);
        those wait for state or a late ack instead.  ``None`` disables it.
        """
        self.provider = provider
        self.strategy = Strategy(strategy)
        self._reassert_after = reassert_after
        if isinstance(timeout, int):
            self._timeout: dict[OpKind, int] = {k: timeout for k in OpKind}
        else:
            self._timeout = {k: int(v) for k, v in timeout.items()}
            for k in OpKind:
                self._timeout.setdefault(k, 5)

        self._desired: dict[str, Desired] = {}
        self._last_generation: dict[str, int] = {}
        self._incarnations: dict[str, Incarnation] = {}
        self._active: dict[str, str | None] = {}
        self._intents: list[Intent] = []
        self._by_op: dict[str, Intent] = {}
        self._journal: list[Event] = []
        self._warned: set[str] = set()
        self._adopt_pending: dict[str, tuple[int, int]] = {}
        self._reasserted: set[str] = set()

    # -- public API -------------------------------------------------------
    @property
    def journal(self) -> tuple[Event, ...]:
        return tuple(self._journal)

    def desired(self, logical: str) -> Desired | None:
        return self._desired.get(logical)

    def all_desired(self) -> dict[str, Desired]:
        return dict(self._desired)

    def incarnation(self, logical: str) -> Incarnation | None:
        name = self._active.get(logical)
        inc = self._incarnations.get(name) if name else None
        return inc if inc is not None and inc.status != "removed" else None

    def incarnations(self) -> dict[str, Incarnation]:
        """All incarnations this controller ever created, including quarantined."""
        return dict(self._incarnations)

    def intents(self, logical: str | None = None) -> tuple[Intent, ...]:
        if logical is None:
            return tuple(self._intents)
        return tuple(i for i in self._intents if i.logical == logical)

    def unknown(self, logical: str | None = None) -> tuple[Intent, ...]:
        return tuple(i for i in self.intents(logical) if i.status == "unknown")

    def declare(self, logical: str, capacity: int | None) -> int:
        """Declare a new spec.  Returns the generation assigned.

        Idempotent: re-declaring the current spec does not bump the generation.
        """
        if capacity is not None and capacity < 0:
            raise ValueError("capacity must be non-negative")
        current = self._desired.get(logical)
        if current is not None and current.capacity == capacity:
            return current.generation
        generation = self._last_generation.get(logical, 0) + 1
        self._last_generation[logical] = generation
        self._desired[logical] = Desired(generation, capacity)
        self._record("declare", f"{logical} -> {self._desired[logical].render()} (g{generation})")
        return generation

    # -- reconcile --------------------------------------------------------
    def reconcile(self) -> tuple[str, ...]:
        """One reconciliation pass.  Returns the labels of dispatched ops."""
        self._receive_acks()
        epoch, snapshot = self.provider.snapshot()
        resources = {r.name: r for r in snapshot}
        # Confirm by state *before* declaring a deadline expiry: an effect that
        # is already visible is a known outcome even if the ack never arrived.
        self._resolve_from_state(resources)
        self._expire_deadlines()

        dispatched: list[str] = []
        for logical in sorted(self._desired):
            dispatched.extend(self._plan(logical, resources))
        dispatched.extend(self._cleanup_retired(resources))

        if self.strategy is Strategy.WAIT:
            self._warn_about_late_effects(resources)
        return tuple(dispatched)

    # -- ack intake -------------------------------------------------------
    def _receive_acks(self) -> None:
        now_epoch = self.provider.epoch()
        for ack in self.provider.take_acks():
            intent = self._by_op.get(ack.op_id)
            if intent is None:
                self._record("foreign", f"ack {ack.op_id} does not belong to this controller; ignored")
                continue
            if intent.status == "resolved":
                self._record("duplicate", f"ack {ack.op_id} arrived again; ignored")
                continue
            was_unknown = intent.status == "unknown"
            intent.ack = ack
            intent.status = "resolved"
            prefix = "late ack after timeout" if was_unknown else "ack"
            if ack.verdict is AckKind.BENIGN:
                self._record("ack", f"{prefix} {intent.label}: BENIGN ({ack.reason}); no effect")
            else:
                detail = f"{prefix} {intent.label}: OK"
                if ack.capacity is not None:
                    detail += f", capacity={ack.capacity}"
                self._record("ack", detail)
            if ack.verdict is AckKind.OK and ack.epoch < now_epoch:
                # The provider moved on (a destructive op happened elsewhere).
                # The ack is historical evidence only; state wins.
                self._record(
                    "stale",
                    f"{intent.label}: ack from epoch {ack.epoch}, provider now epoch "
                    f"{now_epoch}; trusting state only",
                )

    # -- deadlines --------------------------------------------------------
    def _expire_deadlines(self) -> None:
        now = self.provider.now()
        for intent in self._intents:
            if intent.status != "pending" or now < intent.deadline:
                continue
            intent.status = "unknown"
            self._record(
                "timeout",
                f"{intent.label}: no report by deadline (t={intent.deadline}); "
                "outcome UNKNOWN, not failure",
            )
        self._reassert_stale_unknowns(now)

    def _reassert_stale_unknowns(self, now: int) -> None:
        """After a long unexplained silence on an idempotent absolute write,
        re-assert the *current spec*.  This is not a retry of the old operation:
        it is a fresh request for the desired value, and it is only issued when
        the observed state still does not satisfy the spec.  CREATE and DELETE
        remain unknown: repeating them is unsafe, so we keep waiting.
        """
        if self._reassert_after is None:
            return
        for intent in self._intents:
            if intent.status != "unknown" or intent.op.op_id in self._reasserted:
                continue
            if intent.kind not in (OpKind.EXPAND, OpKind.SHRINK):
                continue
            if now < intent.deadline + self._reassert_after:
                continue
            inc = self._incarnations.get(intent.incarnation)
            if inc is None or inc.status != "active":
                continue
            desired = self._desired.get(intent.logical)
            observed = self.provider.effective(intent.incarnation)
            if desired is None or desired.capacity is None or observed is None:
                continue
            if observed.capacity == desired.capacity:
                continue
            self._reasserted.add(intent.op.op_id)
            self._record(
                "reassert",
                f"{intent.label}: still unknown after {now - intent.deadline} extra ticks; "
                f"re-asserting desired {desired.capacity} (not retrying the old op)",
            )
            kind = OpKind.EXPAND if desired.capacity > observed.capacity else OpKind.SHRINK
            self._dispatch(inc, kind, desired.generation, desired.capacity)

    # -- observation ------------------------------------------------------
    def _resolve_from_state(self, resources: Mapping[str, ResourceState]) -> None:
        for intent in self._intents:
            if intent.status == "resolved":
                continue
            observed = resources.get(intent.incarnation)
            if intent.kind is OpKind.DELETE:
                if observed is None:
                    intent.status = "resolved"
                    self._record(
                        "observed",
                        f"{intent.label}: resource is absent; outcome confirmed by state",
                    )
                continue
            if observed is None:
                continue
            if observed.generation == intent.generation and (
                intent.target is None or observed.capacity == intent.target
            ):
                intent.status = "resolved"
                self._record(
                    "observed",
                    f"{intent.label}: effective {observed.generation}/{observed.capacity} "
                    "matches the operation; confirmed by state",
                )

    # -- planning ---------------------------------------------------------
    def _plan(self, logical: str, resources: Mapping[str, ResourceState]) -> list[str]:
        desired = self._desired[logical]
        inc = self.incarnation(logical)

        if inc is None:
            inc = self._adopt(logical, resources)

        if desired.capacity is None:
            if inc is None:
                return []
            actions = self._ensure_absent(inc, resources)
            if inc.status == "removed":
                self._active[logical] = None
            return actions

        if inc is None:
            inc = self._new_incarnation(logical, desired.generation)
        elif (
            self.strategy is Strategy.ISOLATE
            and inc.generation != desired.generation
            and self._unresolved(inc)
        ):
            inc = self._isolate(logical, desired.generation, inc)
        return self._ensure_capacity(inc, desired, resources)

    def _adopt(self, logical: str, resources: Mapping[str, ResourceState]) -> Incarnation | None:
        """Take over a physical resource that already exists under the logical
        name, without issuing a create.  This is how a controller started
        against live infrastructure, or a delete of pre-existing state, works.

        The adopted generation is the controller's declared generation: the
        provider's own generation number is not a spec version we authored, so
        using it would confuse later reconciliation.
        """
        existing = self._incarnations.get(logical)
        if existing is not None and existing.status != "removed":
            self._active[logical] = existing.name
            return existing
        observed = resources.get(logical)
        if observed is None:
            return None
        inc = Incarnation(
            logical=logical,
            name=logical,
            generation=self._desired[logical].generation,
            status="active",
        )
        self._incarnations[logical] = inc
        self._active[logical] = logical
        self._adopt_pending[logical] = (observed.generation, observed.capacity)
        self._record(
            "adopt",
            f"{logical}: adopted existing resource at generation {observed.generation}, "
            f"capacity {observed.capacity}",
        )
        return inc

    def _ensure_capacity(
        self,
        inc: Incarnation,
        desired: Desired,
        resources: Mapping[str, ResourceState],
    ) -> list[str]:
        if any(i.kind is OpKind.DELETE and i.status != "resolved" for i in self._intents if i.incarnation == inc.name):
            return []  # never write over a delete whose outcome is not known

        observed = resources.get(inc.name)
        if observed is None:
            if self._has_open(inc, OpKind.CREATE) or self._has_open(inc, OpKind.DELETE):
                return []  # an earlier create/delete is still unresolved: do not guess
            return self._dispatch(inc, OpKind.CREATE, desired.generation, desired.capacity)

        adopted = self._adopt_pending.pop(inc.name, None)
        if adopted is not None:
            # A pre-existing resource was adopted.  Its provider generation is
            # not one we authored, so the first adjustment is always an
            # absolute set relative to the *observed* capacity.
            if observed.capacity == desired.capacity:
                return []
            kind = OpKind.EXPAND if desired.capacity > observed.capacity else OpKind.SHRINK
            return self._dispatch(inc, kind, desired.generation, desired.capacity)

        if observed.generation < desired.generation:
            self._record(
                "stale",
                f"{inc.name}: effective generation {observed.generation} does not yet "
                f"reflect desired g{desired.generation}; re-asserting the spec",
            )
            kind = OpKind.EXPAND if desired.capacity >= observed.capacity else OpKind.SHRINK
            return self._dispatch_once(inc, kind, desired.generation, desired.capacity)

        if observed.capacity == desired.capacity:
            inc.generation = desired.generation
            return []
        kind = OpKind.EXPAND if desired.capacity > observed.capacity else OpKind.SHRINK
        return self._dispatch_once(inc, kind, desired.generation, desired.capacity)

    def _ensure_absent(
        self, inc: Incarnation, resources: Mapping[str, ResourceState]
    ) -> list[str]:
        if self._unresolved(inc):
            # Never issue an irreversible operation while any earlier write on
            # this incarnation has an unknown outcome.
            return []
        observed = resources.get(inc.name)
        if observed is None:
            if inc.status == "active":
                inc.status = "removed"
                self._record("removed", f"{inc.name}: absent; incarnation retired")
            elif inc.status == "retired":
                inc.status = "removed"
                self._record("removed", f"quarantine {inc.name}: absent")
            return []
        return self._dispatch(
            inc, OpKind.DELETE, inc.generation, None,
            expected_ids=frozenset({observed.identity}),
        )

    def _cleanup_retired(self, resources: Mapping[str, ResourceState]) -> list[str]:
        actions: list[str] = []
        for name in sorted(self._incarnations):
            inc = self._incarnations[name]
            if inc.status != "retired":
                continue
            actions.extend(self._ensure_absent(inc, resources))
        return actions

    def _warn_about_late_effects(self, resources: Mapping[str, ResourceState]) -> None:
        """WAIT keeps accepting corrections; make the risk visible."""
        for name in sorted(self._incarnations):
            inc = self._incarnations[name]
            if inc.status != "active":
                continue
            observed = resources.get(name)
            desired = self._desired.get(inc.logical)
            if observed is None or desired is None or desired.capacity is None:
                continue
            key = f"correct:{name}:{observed.generation}"
            if observed.generation < desired.generation and key not in self._warned:
                self._warned.add(key)
                self._record(
                    "correct",
                    f"{name}: serving stale generation {observed.generation} while desired is "
                    f"g{desired.generation}; correction in flight",
                )

    # -- dispatch ---------------------------------------------------------
    def _dispatch_once(
        self, inc: Incarnation, kind: OpKind, generation: int, target: int | None
    ) -> list[str]:
        if self._has_open(inc, kind, generation, target):
            return []
        return self._dispatch(inc, kind, generation, target)

    def _dispatch(
        self,
        inc: Incarnation,
        kind: OpKind,
        generation: int,
        target: int | None,
        expected_ids: frozenset[str] = frozenset(),
    ) -> list[str]:
        op = self.provider.submit(
            kind=kind,
            resource=inc.name,
            generation=generation,
            target_capacity=target,
            expected_ids=expected_ids,
        )
        intent = Intent(
            logical=inc.logical,
            incarnation=inc.name,
            generation=generation,
            kind=kind,
            target=target,
            op=op,
            deadline=self.provider.now() + self._timeout[kind],
        )
        self._intents.append(intent)
        self._by_op[op.op_id] = intent
        inc.generation = generation
        self._record(
            "dispatch",
            f"{intent.label}: submitted as {op.op_id} (deadline t={intent.deadline})",
        )
        return [intent.label]

    def _has_open(
        self,
        inc: Incarnation,
        kind: OpKind,
        generation: int | None = None,
        target: int | None = None,
    ) -> bool:
        for intent in self._intents:
            if intent.incarnation != inc.name:
                continue
            if intent.kind is not kind or intent.status == "resolved":
                continue
            if generation is None:
                return True
            if intent.generation == generation and intent.target == target:
                return True
        return False

    def _unresolved(self, inc: Incarnation) -> tuple[Intent, ...]:
        return tuple(i for i in self._intents if i.incarnation == inc.name and i.status != "resolved")

    # -- incarnations -----------------------------------------------------
    def _new_incarnation(self, logical: str, generation: int) -> Incarnation:
        has_live = any(
            inc for inc in self._incarnations.values()
            if inc.logical == logical and inc.status != "removed"
        )
        if has_live:
            name = f"{logical}#g{generation}"
        else:
            name = logical
        inc = Incarnation(logical=logical, name=name, generation=generation, status="active")
        self._incarnations[name] = inc
        self._active[logical] = name
        self._record("create", f"incarnation {name} for g{generation} ({self.strategy.value})")
        return inc

    def _isolate(self, logical: str, generation: int, old: Incarnation) -> Incarnation:
        old.status = "retired"
        fresh = self._new_incarnation(logical, generation)
        self._record(
            "quarantine",
            f"{old.name}: retired and quarantined while {fresh.name} is created; "
            "it will not be deleted until its outcome is known",
        )
        return fresh

    # -- journal ----------------------------------------------------------
    def _record(self, kind: str, text: str) -> None:
        self._journal.append(Event(self.provider.now(), kind, text))

    # -- description ------------------------------------------------------
    def describe(self) -> dict[str, dict[str, object]]:
        out: dict[str, dict[str, object]] = {}
        for logical, desired in sorted(self._desired.items()):
            inc = self.incarnation(logical)
            out[logical] = {
                "desired": desired.render(),
                "generation": desired.generation,
                "incarnation": None if inc is None else inc.name,
                "unknown_intents": [i.label for i in self.unknown(logical)],
            }
        return out
