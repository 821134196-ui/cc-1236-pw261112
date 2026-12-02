"""Tests for the provider's hostile semantics and the controller's invariants.

Run with:  python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import unittest

from cloudres.controller import Controller, Strategy
from cloudres.provider import (
    AckKind,
    OpKind,
    Provider,
    ProviderConfig,
)
from cloudres.scenarios import (
    delete_and_recreate,
    late_grant_vs_newer_shrink,
    timeout_is_not_failure,
)


class ProviderTests(unittest.TestCase):
    def test_effective_generation_reflects_last_applied_write(self):
        p = Provider(default=ProviderConfig(intended_wait=2, late=0))
        p.seed_resource("r", 1, 4)
        p.submit(OpKind.EXPAND, "r", 2, target_capacity=10)
        p.advance(2)
        self.assertEqual(p.effective("r").generation, 2)
        self.assertEqual(p.effective("r").capacity, 10)

    def test_old_operation_applying_later_rolls_generation_back(self):
        p = Provider(
            configs={
                ("EXPAND", 1): ProviderConfig(intended_wait=4),
                ("SHRINK", 2): ProviderConfig(intended_wait=1),
            },
            default=ProviderConfig(intended_wait=1),
        )
        p.seed_resource("r", 1, 4)
        p.submit(OpKind.EXPAND, "r", 1, target_capacity=10)
        p.submit(OpKind.SHRINK, "r", 2, target_capacity=3)
        p.advance(2)
        self.assertEqual(p.effective("r").generation, 2)  # shrink applied
        p.advance(3)
        self.assertEqual(p.effective("r").generation, 1)  # old expand applied later
        self.assertEqual(p.effective("r").capacity, 10)

    def test_reports_can_arrive_out_of_order(self):
        p = Provider(
            configs={
                ("EXPAND", 1): ProviderConfig(intended_wait=4),
                ("SHRINK", 2): ProviderConfig(intended_wait=1),
            },
            default=ProviderConfig(intended_wait=1),
        )
        p.seed_resource("r", 1, 4)
        p.submit(OpKind.EXPAND, "r", 1, target_capacity=10)
        p.submit(OpKind.SHRINK, "r", 2, target_capacity=3)
        p.advance(2)
        early = p.take_acks()
        self.assertEqual([a.kind for a in early], [OpKind.SHRINK])
        p.advance(2)
        late = p.take_acks()
        self.assertEqual([a.kind for a in late], [OpKind.EXPAND])
        self.assertEqual(late[0].generation, 1)

    def test_silent_operation_is_a_real_effect_with_no_ack(self):
        p = Provider(
            configs={("EXPAND", 1): ProviderConfig(intended_wait=3, late=-1)},
            default=ProviderConfig(intended_wait=1),
        )
        p.seed_resource("r", 1, 4)
        p.submit(OpKind.EXPAND, "r", 1, target_capacity=9)
        p.advance(3)
        self.assertEqual(p.effective("r").capacity, 9)   # effect happened
        self.assertEqual(p.take_acks(), ())              # but never reported

    def test_hard_timeout_abandons_without_effect(self):
        p = Provider(default=ProviderConfig(intended_wait=99, late=0, hard_timeout=3))
        p.seed_resource("r", 1, 4)
        p.submit(OpKind.EXPAND, "r", 1, target_capacity=9)
        p.advance(5)
        self.assertEqual(p.effective("r").capacity, 4)
        self.assertEqual(p.take_acks(), ())  # nothing to report: truly abandoned

    def test_irreversible_delete_requires_expected_identity(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        p.seed_resource("r", 1, 4)
        blind = p.submit(OpKind.DELETE, "r", 2)
        acks = p.take_acks()
        self.assertEqual(
            [a.verdict for a in acks], [AckKind.BENIGN],
            "a delete with no expected identity must be refused",
        )
        self.assertIsNotNone(p.effective("r"))
        guarded = p.submit(OpKind.DELETE, "r", 2, expected_ids=frozenset({"g1"}))
        p.advance(1)
        self.assertIsNone(p.effective("r"))
        self.assertEqual(len(p.take_acks()), 1)

    def test_delete_with_wrong_expected_identity_is_refused(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        p.seed_resource("r", 1, 4)
        p.submit(OpKind.DELETE, "r", 2, expected_ids=frozenset({"g999"}))
        p.advance(1)
        acks = p.take_acks()
        self.assertEqual(acks[0].verdict, AckKind.BENIGN)
        self.assertIsNotNone(p.effective("r"))

    def test_delete_bumps_epoch_so_old_acks_are_stale(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        p.seed_resource("old", 1, 3)
        old_op = p.submit(OpKind.EXPAND, "old", 2, target_capacity=7)
        p.advance(1)
        before = p.epoch()
        p.submit(OpKind.DELETE, "old", 3, expected_ids=frozenset({"g2"}))
        p.advance(1)
        self.assertEqual(p.epoch(), before + 1)
        self.assertGreater(p.take_acks()[-1].epoch, before)
        self.assertEqual(p.ack_of(old_op).epoch, before)

    def test_destructive_create_invalidates_other_resources(self):
        p = Provider(
            configs={("CREATE", 1): ProviderConfig(intended_wait=2, invalidate=True)},
            default=ProviderConfig(intended_wait=1),
        )
        p.seed_resource("a", 1, 2)
        p.seed_resource("b", 1, 2)
        p.submit(OpKind.CREATE, "c", 1)
        p.advance(2)
        self.assertEqual([r.name for r in p.snapshot()[1]], ["c"])


class ControllerInvariantTests(unittest.TestCase):
    def test_timeout_is_unknown_not_failure(self):
        p = Provider(
            configs={("CREATE", 1): ProviderConfig(intended_wait=5, late=1)},
            default=ProviderConfig(intended_wait=1),
        )
        c = Controller(p, Strategy.WAIT, timeout=2)
        c.declare("q", 7)
        c.reconcile()
        p.advance(3)
        c.reconcile()
        unknown = c.unknown()
        self.assertEqual(len(unknown), 1, "a timeout must be recorded as an unknown intent")
        self.assertEqual(unknown[0].status, "unknown")
        self.assertEqual(len(c.intents()), 1, "no duplicate operation may be issued")
        # later the effect becomes visible; the controller adopts it
        p.advance(2)
        c.reconcile()
        self.assertEqual(c.unknown(), ())
        self.assertEqual(p.effective("q").capacity, 7)

    def test_no_irreversible_op_while_outcome_unknown(self):
        p = Provider(
            configs={("DELETE", 1): ProviderConfig(intended_wait=5, late=-1)},
            default=ProviderConfig(intended_wait=1),
        )
        p.seed_resource("x", 1, 4)
        c = Controller(p, Strategy.WAIT, timeout=2)
        c.declare("x", None)
        c.reconcile()
        p.advance(3)
        c.reconcile()
        self.assertEqual(len(c.unknown()), 1)
        delete_intents = [i for i in c.intents() if i.kind is OpKind.DELETE]
        self.assertEqual(len(delete_intents), 1, "no second delete may be issued while unknown")

    def test_declaration_may_lower_spec_while_previous_unknown(self):
        p = Provider(
            configs={("EXPAND", 1): ProviderConfig(intended_wait=9, hard_timeout=40)},
            default=ProviderConfig(intended_wait=1),
        )
        p.seed_resource("s", 1, 4)
        c = Controller(p, Strategy.WAIT, timeout=2)
        c.declare("s", 20)          # g1, slow
        c.reconcile()
        p.advance(3)
        c.reconcile()
        self.assertEqual(len(c.unknown()), 1)
        g = c.declare("s", 2)       # g2: smaller, accepted immediately
        self.assertEqual(g, 2)
        c.reconcile()               # must not raise
        self.assertEqual(c.desired("s").capacity, 2)

    def test_isolate_never_writes_to_unresolved_incarnation(self):
        p = Provider(
            configs={
                ("EXPAND", 1): ProviderConfig(intended_wait=6, late=0),
                ("CREATE", 2): ProviderConfig(intended_wait=1, late=0),
            },
            default=ProviderConfig(intended_wait=1),
        )
        p.seed_resource("v", 1, 4)
        c = Controller(p, Strategy.ISOLATE, timeout=10)  # no timeout: resolve later
        c.declare("v", 10)
        c.reconcile()
        p.advance(1)
        c.declare("v", 3)
        c.reconcile()
        writers = [i for i in c.intents() if i.incarnation == "v"]
        self.assertEqual(len(writers), 1, "ISOLATE must not write to a busy incarnation")
        self.assertEqual(writers[0].kind, OpKind.EXPAND)

    def test_late_expand_after_shrink_converges_both_strategies(self):
        for strategy in (Strategy.WAIT, Strategy.ISOLATE):
            trace = late_grant_vs_newer_shrink(strategy, timeout=5, horizon=12)
            self.assertGreaterEqual(trace.converged_at, 0, f"{strategy} never converged")
            self.assertEqual(trace.final_capacity, 3)
            # no pending unknown at the end implies every reported effect was seen

    def test_isolate_occupies_more_capacity_than_wait_but_converges_faster_or_equal(self):
        wait = late_grant_vs_newer_shrink(Strategy.WAIT)
        isolate = late_grant_vs_newer_shrink(Strategy.ISOLATE)
        self.assertGreater(isolate.peak_capacity, wait.peak_capacity)
        self.assertGreater(isolate.integrated_capacity, wait.integrated_capacity)
        # ISOLATE serves the newest spec earlier because it never waits on the
        # busy resource; it pays with a second live resource.
        self.assertLessEqual(isolate.converged_at, wait.converged_at or 10**9)
        self.assertEqual(wait.final_capacity, 3)
        self.assertEqual(isolate.final_capacity, 3)


class ScenarioSmokeTests(unittest.TestCase):
    def test_timeout_scenario_text(self):
        text = timeout_is_not_failure()
        self.assertIn("duplicate dispatch : False", text)
        self.assertIn("UNKNOWN, not failure", text)

    def test_delete_and_recreate_text(self):
        text = delete_and_recreate()
        self.assertIn("quarantined", text.lower())
        self.assertIn("late ack after timeout", text)
        self.assertIn("generation=2", text)
        self.assertNotIn("Traceback", text)


if __name__ == "__main__":
    unittest.main()
