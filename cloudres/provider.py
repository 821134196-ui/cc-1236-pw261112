"""Simulated cloud provider with actual effective generations.

The provider is deliberately hostile, modelling what real APIs do and what
client-side "a timeout means failure" logic gets wrong:

* **Actual effective generation.**  Each resource stores the ``(generation,
  capacity)`` of the *last write that actually applied*.  The provider never
  reorders writes by generation number: an old expand that applies after a
  newer shrink overwrites it and rolls the effective generation *backwards*.
  Reading state returns that effective generation, not the newest requested one.
* **Out-of-order reports.**  Acks are point records stamped when the operation
  applied.  An operation submitted earlier can report after one submitted
  later; an ack can arrive long after the client stopped listening.  Silence
  is not failure.
* **Irreversible operations.**  ``DELETE`` bumps the epoch.  Acks produced
  under an older epoch cannot be trusted against the new one, because the
  provider can no longer account for everything that existed.
* **Guarded irreversible operations.**  ``DELETE`` is refused unless the caller
  supplies the identity it expects to remove (``expected_ids``); the provider
  never purges a resource it cannot account for.  A blind retry cannot delete
  the wrong object.
* **Provider-side deadlines.**  ``hard_timeout`` abandons an operation with no
  effect and no ack.  The client cannot distinguish that from "still running"
  by silence alone; it must verify by state.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping


class OpKind(str, Enum):
    CREATE = "CREATE"
    EXPAND = "EXPAND"
    SHRINK = "SHRINK"
    DELETE = "DELETE"


class AckKind(str, Enum):
    OK = "OK"
    BENIGN = "BENIGN"   # refused or no-op: nothing irreversible happened


@dataclass(frozen=True)
class ProviderConfig:
    """Per ``(operation kind, generation)`` promises of the provider.

    ``intended_wait``  how long the operation runs before it applies.
    ``late``           report delay after apply; ``< 0`` means *never report*
                       (the effect is only discoverable by reading state).
    ``hard_timeout``   abandon the operation (no apply, no ack) after N units.
    ``invalidate``     CREATE only: purge every resource and bump the epoch.
    ``benign``         refuse outright with this reason.
    ``grants``         capacity values the op may apply if no explicit target.
    ``chaotic``       1-in-N operations take ``jitter`` extra units (deterministic).
    ``once``          apply this config only to the first operation of the key;
                      later operations use the default (models a transient
                      provider failure, not a permanently broken operation).
    """

    intended_wait: int = 0
    late: int = 0
    hard_timeout: int | None = None
    invalidate: bool = False
    benign: str | None = None
    grants: tuple[int, ...] = ()
    chaotic: int = 0
    jitter: int = 3
    once: bool = False


@dataclass(frozen=True)
class Op:
    """One operation handed to the provider."""

    op_id: str
    kind: OpKind
    resource: str
    generation: int
    epoch: int
    target_capacity: int | None
    expected_ids: frozenset[str]
    submitted_at: int

    @property
    def label(self) -> str:
        cap = "" if self.target_capacity is None else f" cap={self.target_capacity}"
        return f"{self.kind.value}(g{self.generation}{cap})"


@dataclass(frozen=True)
class Ack:
    """Point record of an operation outcome, possibly reported out of order."""

    op_id: str
    kind: OpKind
    resource: str
    generation: int
    epoch: int                # epoch in force when the effect applied
    verdict: AckKind
    capacity: int | None = None
    applied_at: int | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ResourceState:
    name: str
    generation: int
    capacity: int

    @property
    def identity(self) -> str:
        return f"g{self.generation}"


class Provider:
    """Event-driven single-threaded provider.  Time only moves via ``advance``."""

    def __init__(
        self,
        configs: Mapping[tuple[str, int], ProviderConfig] | None = None,
        default: ProviderConfig | None = None,
        seed: int = 0,
    ) -> None:
        self._configs = dict(configs or {})
        self._default = default or ProviderConfig()
        self._seed = seed

        self._now = 0
        self._seq = 0
        self._epoch = 1

        self._ops: dict[str, Op] = {}
        self._apply_at: dict[str, int | None] = {}
        self._abandon_at: dict[str, int | None] = {}
        self._done: set[str] = set()
        self._acks: dict[str, Ack] = {}
        self._silent: set[str] = set()
        self._delivered: set[str] = set()

        self._resources: dict[str, ResourceState] = {}
        self._tombstones: dict[str, tuple[str, int, int]] = {}  # name -> (identity, gen, epoch)
        # Each operation locks in the config it was submitted under; a ``once``
        # config must not leak into re-assertions of the same generation.
        self._op_cfg: dict[str, ProviderConfig] = {}
        self._key_uses: dict[tuple[str, int], int] = {}

    # -- clock ------------------------------------------------------------
    def now(self) -> int:
        return self._now

    def advance(self, delta: int) -> int:
        if delta < 0:
            raise ValueError("provider time is monotonic")
        self._now += delta
        self._settle()
        return self._now

    def set_now(self, t: int) -> None:
        if t < self._now:
            raise ValueError("provider time is monotonic")
        self._now = t
        self._settle()

    def seed_resource(self, name: str, generation: int, capacity: int) -> None:
        self._resources[name] = ResourceState(name, generation, capacity)

    # -- config -----------------------------------------------------------
    def cfg(self, kind: OpKind, generation: int) -> ProviderConfig:
        return self._configs.get((kind.value, generation), self._default)

    def _resolve_cfg(self, kind: OpKind, generation: int) -> ProviderConfig:
        base = self.cfg(kind, generation)
        if not base.once:
            return base
        key = (kind.value, generation)
        used = self._key_uses.get(key, 0)
        return base if used == 0 else self._default

    # -- reading ----------------------------------------------------------
    def epoch(self) -> int:
        return self._epoch

    def snapshot(self) -> tuple[int, tuple[ResourceState, ...]]:
        self._settle()
        return self._epoch, tuple(sorted(self._resources.values(), key=lambda r: r.name))

    def effective(self, name: str) -> ResourceState | None:
        self._settle()
        return self._resources.get(name)

    def tombstone(self, name: str) -> tuple[str, int, int] | None:
        return self._tombstones.get(name)

    def capacities(self) -> dict[str, int]:
        self._settle()
        return {n: r.capacity for n, r in self._resources.items()}

    def generations(self) -> dict[str, int]:
        self._settle()
        return {n: r.generation for n, r in self._resources.items()}

    def total_capacity(self) -> int:
        self._settle()
        return sum(r.capacity for r in self._resources.values())

    # -- submission -------------------------------------------------------
    def submit(
        self,
        kind: OpKind,
        resource: str,
        generation: int,
        target_capacity: int | None = None,
        expected_ids: frozenset[str] = frozenset(),
    ) -> Op:
        self._seq += 1
        op = Op(f"op-{self._seq:04d}", kind, resource, generation, self._epoch,
                target_capacity, frozenset(expected_ids), self._now)
        self._ops[op.op_id] = op

        refusal = self._guard(op)
        if refusal is not None:
            # Refused synchronously: nothing irreversible happened, so the
            # refusal is a normal (immediately reportable) ack, not silence.
            self._commit(Ack(op.op_id, kind, resource, generation, self._epoch,
                             AckKind.BENIGN, applied_at=self._now, reason=refusal))
            self._done.add(op.op_id)
            return op

        cfg = self._resolve_cfg(kind, generation)
        self._op_cfg[op.op_id] = cfg
        self._key_uses[(kind.value, generation)] = self._key_uses.get((kind.value, generation), 0) + 1
        jitter = self._jitter(op.op_id, cfg)
        apply_at = self._now + cfg.intended_wait + jitter
        abandon_at = None
        if cfg.hard_timeout is not None:
            abandon_at = self._now + cfg.hard_timeout
            if abandon_at < apply_at:
                apply_at = None
                self._silent.add(op.op_id)
        self._apply_at[op.op_id] = apply_at
        self._abandon_at[op.op_id] = abandon_at
        return op

    def _guard(self, op: Op) -> str | None:
        if op.kind is OpKind.DELETE and not op.expected_ids:
            return "delete refused: caller supplied no expected identity"
        return None

    def _jitter(self, op_id: str, cfg: ProviderConfig) -> int:
        if cfg.chaotic <= 0:
            return 0
        rng = random.Random(f"{self._seed}:{op_id}")
        return cfg.jitter if rng.randrange(cfg.chaotic) == 0 else 0

    # -- application ------------------------------------------------------
    def _settle(self) -> None:
        while True:
            due = [
                op_id for op_id in self._ops
                if op_id not in self._done
                and (
                    (self._abandon_at.get(op_id) is not None
                     and self._abandon_at[op_id] <= self._now)
                    or (self._apply_at.get(op_id) is not None
                        and self._apply_at[op_id] <= self._now)
                )
            ]
            if not due:
                return
            def key(op_id: str) -> tuple[int, str]:
                at = self._apply_at.get(op_id)
                if at is None:
                    at = self._abandon_at.get(op_id) or 0
                return (at, op_id)
            due.sort(key=key)
            for op_id in due:
                if op_id in self._done:
                    continue
                op = self._ops[op_id]
                abandon_at = self._abandon_at.get(op_id)
                if abandon_at is not None and abandon_at <= self._now and self._apply_at.get(op_id) is None:
                    # abandoned provider-side: no effect, no report
                    self._silent.add(op_id)
                    self._done.add(op_id)
                    continue
                at = self._apply_at.get(op_id)
                if at is not None and at <= self._now:
                    self._apply(op, at)
                    self._done.add(op_id)

    def _apply(self, op: Op, at: int) -> None:
        cfg = self._op_cfg.get(op.op_id, self._default)
        grant = self._grant(op, cfg)

        if cfg.invalidate:
            self._resources.clear()
            self._tombstones.clear()
            self._epoch += 1
        epoch = self._epoch

        if op.kind is OpKind.CREATE:
            self._resources[op.resource] = ResourceState(op.resource, op.generation, grant or 0)
        elif op.kind in (OpKind.EXPAND, OpKind.SHRINK):
            if op.resource not in self._resources:
                self._commit(Ack(op.op_id, op.kind, op.resource, op.generation, epoch,
                                 AckKind.BENIGN, applied_at=at,
                                 reason="no-op: resource absent"))
                return
            if op.kind is OpKind.SHRINK and op.target_capacity is not None:
                floor = self._floor(op.resource)
                if op.target_capacity < floor:
                    self._commit(Ack(op.op_id, op.kind, op.resource, op.generation, epoch,
                                     AckKind.BENIGN, applied_at=at,
                                     reason=f"shrink below floor {floor} refused"))
                    return
            # Last write wins, whatever the generation numbers say.  An old
            # expand applying late rolls the effective generation backwards.
            self._resources[op.resource] = ResourceState(op.resource, op.generation, grant or 0)
        elif op.kind is OpKind.DELETE:
            cur = self._resources.get(op.resource)
            if cur is None:
                self._commit(Ack(op.op_id, op.kind, op.resource, op.generation, epoch,
                                 AckKind.BENIGN, applied_at=at,
                                 reason="no-op: resource already absent"))
                return
            if cur.identity not in op.expected_ids:
                self._commit(Ack(op.op_id, op.kind, op.resource, op.generation, epoch,
                                 AckKind.BENIGN, applied_at=at,
                                 reason=f"refused: identity mismatch, found {cur.identity}"))
                return
            del self._resources[op.resource]
            self._tombstones[op.resource] = (cur.identity, cur.generation, epoch)
            self._epoch += 1
            epoch += 1
            self._commit(Ack(op.op_id, op.kind, op.resource, op.generation, epoch,
                             AckKind.OK, applied_at=at))
            return

        self._commit(Ack(op.op_id, op.kind, op.resource, op.generation, epoch,
                         AckKind.OK, capacity=grant, applied_at=at))

    def _floor(self, name: str) -> int:
        return 0

    def _grant(self, op: Op, cfg: ProviderConfig) -> int | None:
        if op.target_capacity is not None:
            return op.target_capacity
        if len(cfg.grants) == 1:
            return cfg.grants[0]
        if cfg.grants:
            idx = sum(ord(c) for c in op.op_id) % len(cfg.grants)
            return cfg.grants[idx]
        return None

    def _commit(self, ack: Ack) -> None:
        self._acks.setdefault(ack.op_id, ack)

    # -- reporting --------------------------------------------------------
    def take_acks(self) -> tuple[Ack, ...]:
        """Deliver every ready, not-yet-delivered report.

        Sorting is by application time (not submission), so a late older op
        reports after a newer one.  Reports of ops configured with ``late < 0``
        or abandoned provider-side are never delivered -- their effects can only
        be found by reading state.
        """
        self._settle()
        ready = []
        for op in self._ops.values():
            if op.op_id in self._delivered or op.op_id in self._silent:
                continue
            ack = self._acks.get(op.op_id)
            if ack is None:
                continue
            if ack.applied_at is not None:
                cfg = self._op_cfg.get(ack.op_id, self._default)
                if cfg.late < 0:
                    continue
                if ack.applied_at + cfg.late > self._now:
                    continue
            ready.append(ack)
        ready.sort(key=lambda a: (a.applied_at is None, a.applied_at or 0, a.op_id))
        for ack in ready:
            self._delivered.add(ack.op_id)
        return tuple(ready)

    def ack_of(self, op: Op) -> Ack | None:
        return self._acks.get(op.op_id)
