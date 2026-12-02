# Cloud resource declaration controller

A minimal but faithful model of a Kubernetes-style declarative reconciler talking
to a provider that is not as well-behaved as the client assumes.  Standard-library
Python only; run the tests with `python -m unittest discover -s tests -t .`, the
demo with `python -m cloudres.scenarios`.

## The four hardening requirements

1. **Spec edits on the same object.**
   `Controller.declare(logical, capacity)` bumps a per-object generation.  Re-declaring
   the same capacity is idempotent.  Desired capacity is compared against the
   provider's *effective* state (`(generation, capacity)` of the last applied
   write), never against the controller's last request.

2. **Delete and recreate.**
   `declare(logical, None)` means "delete".  A delete is only dispatched when every
   earlier write on that physical resource has a resolved outcome, and it carries
   the identity the controller currently observes.  The provider refuses a delete
   whose expected identity does not match, so a recreate that changed the object
   cannot be silently destroyed.

3. **A timeout is not a failure.**
   Each intent has a client deadline.  Expiry changes its status to `unknown`;
   it is never retried, never marked failed, and no irreversible operation is issued
   to "clean up" it.  Reconciliation continues: the effect may already be visible
   (state check), or the ack may arrive much later.  Both are adopted.

   Optional escape hatch (`Controller(..., reassert_after=N)`): if an
   *idempotent absolute capacity write* (EXPAND/SHRINK) stays unknown for `N`
   extra ticks and the observed state still does not match the spec, the
   controller issues a **new** absolute request for the *current* desired
   capacity.  This models a provider that silently abandoned the write
   (`hard_timeout`).  It is not a retry of the old operation, and CREATE/DELETE
   are never re-asserted, because repeating them is not safe.

4. **Lowering the spec while an older request is unresolved.**
   Always accepted.  How it is served is the strategy knob.

## Provider model (`cloudres/provider.py`)

* **Actual effective generation.**  Resources store the generation of the last
  write that applied.  Writes are *not* ordered by generation number: an old expand
  that applies after a newer shrink rolls the effective generation back to the old
  one.  This is what makes the headline scenario reproducible.
* **Out-of-order reports.**  Acks are point records stamped at apply time and
  delivered when the client polls.  Delivery order is apply order, so an earlier
  operation can report after a later one; a report can also arrive long after
  the client's deadline.
* **Silent completion** (`late < 0`) and **abandonment** (`hard_timeout`): an
  operation can commit with no report ever, or vanish with no effect.  Only
  reading state tells them apart.  `once=True` on a config scopes a transient
  failure to the first operation of a `(kind, generation)` pair, so a later
  re-assertion is not doomed to the same failure.
* **Irreversible operations.**  `DELETE` bumps the *epoch*.  Acks earned under an
  older epoch are flagged stale and used only as historical evidence.
* **Guarded irreversible operations.**  `DELETE` is refused (`BENIGN` ack) unless
  the caller passes `expected_ids`; a destructive `CREATE` (`invalidate=True`)
  purges state and bumps the epoch.

## The two strategies (`cloudres/controller.py`)

`Strategy.WAIT` — one physical resource per logical object; corrections are
allowed even while an earlier write is unknown.  A late effect is detected by the
generation check and corrected.  Cheap in capacity, but the resource can transiently
serve the *old, larger* capacity.

`Strategy.ISOLATE` — never write to a physical resource with an unresolved write.
A new spec gets a fresh incarnation (`object#gN`); the old one is *retired to quarantine*
and deleted only once its outcome is resolved, with the identity check.  The newest
spec is served immediately, at the cost of two live resources during the overlap.

## Headline result: old expand lands after newer shrink

Both runs use the identical provider behaviour.  An expand to 10 is submitted at
t=0 (grants at t=4); the user lowers the spec to 3 at t=1; the shrink applies at
t=2 but the expand overwrites it at t=4, rolling the generation back.

```
                                 WAIT       ISOLATE
final capacity                     3           3
peak capacity                     10          13
integrated capacity-units         45          56
  excess over newest spec          9          20
  held by quarantine               0          22
converged at                     t=5         t=2
```

WAIT converges too (it re-asserts after the rollback at t=4, done at t=5), but
it spends t=2..t=4 at capacity 10 when 3 was requested — that excess is the
"wait for the old result" bill.  ISOLATE serves the new spec from t=2, but keeps
the quarantined old resource alive until t=5; that held capacity is the
"isolate the old resource" bill.  Neither is free; the choice is which bill
you prefer to pay.

## Files

* `cloudres/provider.py` — hostile simulated provider.
* `cloudres/controller.py` — declarative controller, intents, incarnations, strategies.
* `cloudres/scenarios.py` — the three runnable scenarios and the comparison.
* `tests/test_controller.py` + `tests/test_edge_cases.py` — 27 tests pinning provider
  semantics and controller invariants (timeout ≠ failure, no blind irreversible
  op, safe recreate, adoption, stale-ack detection, re-assertion, convergence,
  capacity trade-off).
