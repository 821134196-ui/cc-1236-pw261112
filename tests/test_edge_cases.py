"""Additional adversarial tests: adoption, re-declaration, stale acks, timers."""

from __future__ import annotations

import unittest

from cloudres.controller import Controller, Strategy
from cloudres.provider import AckKind, OpKind, Provider, ProviderConfig


class AdoptionTests(unittest.TestCase):
    def test_delete_of_preexisting_resource_is_adopted_then_removed(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        p.seed_resource("svc", 1, 4)
        c = Controller(p, Strategy.WAIT, timeout=5)
        c.declare("svc", None)
        c.reconcile()
        self.assertEqual(len(c.intents()), 1)
        self.assertIs(c.intents()[0].kind, OpKind.DELETE)
        self.assertEqual(c.intents()[0].generation, 1)
        p.advance(2)
        c.reconcile()
        self.assertIsNone(p.effective("svc"))
        self.assertIsNone(c.incarnation("svc"))

    def test_first_adjustment_after_adoption_is_absolute(self):
        """Adopted provider generation 7 must not make desired g1 look older."""
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        p.seed_resource("db", 7, 4)
        c = Controller(p, Strategy.WAIT, timeout=5)
        c.declare("db", 9)
        c.reconcile()
        intents = c.intents()
        self.assertEqual([i.kind for i in intents], [OpKind.EXPAND])
        self.assertEqual(intents[0].generation, 1)
        p.advance(2)
        c.reconcile()
        self.assertEqual(p.effective("db").capacity, 9)


class RedeclarationTests(unittest.TestCase):
    def test_same_spec_is_idempotent(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        c = Controller(p, Strategy.WAIT, timeout=5)
        self.assertEqual(c.declare("x", 5), 1)
        self.assertEqual(c.declare("x", 5), 1)
        c.reconcile()
        self.assertEqual(len(c.intents()), 1, "first pass creates the resource")
        c.reconcile()
        self.assertEqual(len(c.intents()), 1, "second pass has nothing to do")

    def test_shrink_then_grow_again_without_unknowns(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        c = Controller(p, Strategy.WAIT, timeout=5)
        c.declare("x", 8)
        c.reconcile()
        p.advance(2)
        c.reconcile()
        c.declare("x", 2)
        c.reconcile()
        p.advance(2)
        c.reconcile()
        self.assertEqual(p.effective("x").capacity, 2)
        c.declare("x", 8)
        c.reconcile()
        p.advance(2)
        c.reconcile()
        self.assertEqual(p.effective("x").capacity, 8)
        self.assertEqual(sum(1 for i in c.intents()), 3)


class SafetyTests(unittest.TestCase):
    def test_delete_blocked_until_unknown_shrink_resolves(self):
        p = Provider(
            configs={("SHRINK", 2): ProviderConfig(intended_wait=6, late=0)},
            default=ProviderConfig(intended_wait=1, late=0),
        )
        c = Controller(p, Strategy.WAIT, timeout=2)
        c.declare("r", 8)
        c.reconcile()
        p.advance(2)
        c.reconcile()
        c.declare("r", 3)
        c.reconcile()
        p.advance(1)                     # shrink past deadline: unknown
        c.reconcile()
        c.declare("r", None)             # ask to delete while shrink unknown
        c.reconcile()
        deletes = [i for i in c.intents() if i.kind is OpKind.DELETE]
        self.assertEqual(deletes, [], "delete must wait for the unknown shrink")
        p.advance(10)
        c.reconcile()
        self.assertIsNotNone(p.effective("r"), "resource must survive until delete is safe")

    def test_provider_never_deletes_wrong_identity(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        p.seed_resource("obj", 1, 4)
        c = Controller(p, Strategy.ISOLATE, timeout=5)
        c.declare("obj", None)
        c.reconcile()
        # simulate the resource being replaced under the controller's feet
        p.seed_resource("obj", 99, 4)
        p.advance(2)
        c.reconcile()
        self.assertIsNotNone(p.effective("obj"), "delete with stale identity must be refused")
        rejected = [a for a in c.intents() if a.ack is not None and a.ack.verdict is AckKind.BENIGN]
        self.assertTrue(rejected, "the refusal must be visible as a benign ack")
        # next pass retries with fresh state and succeeds
        p.advance(2)
        c.reconcile()
        self.assertIsNone(p.effective("obj"))

    def test_epoch_bump_marks_older_ack_stale(self):
        p = Provider(default=ProviderConfig(intended_wait=1, late=0))
        p.seed_resource("a", 1, 2)
        p.seed_resource("b", 1, 2)
        c = Controller(p, Strategy.ISOLATE, timeout=5)
        c.declare("a", 5)
        c.reconcile()                      # expand a, applied at t=1
        c.declare("b", None)
        c.reconcile()                      # delete b, applied at t=1 -> bumps epoch
        p.advance(2)
        c.reconcile()                      # both acks collected; one is old-epoch
        stale = [e for e in c.journal if e.kind == "stale" and "ack" in e.text]
        self.assertTrue(stale, "an ack from the old epoch must be reported as stale")


class TimingTests(unittest.TestCase):
    def test_unknown_never_resubmits_even_after_many_ticks(self):
        p = Provider(
            configs={("CREATE", 1): ProviderConfig(intended_wait=100, late=0)},
            default=ProviderConfig(intended_wait=1, late=0),
        )
        c = Controller(p, Strategy.WAIT, timeout=2)
        c.declare("z", 3)
        c.reconcile()
        for _ in range(20):
            p.advance(1)
            c.reconcile()
        self.assertEqual(len(c.intents()), 1)
        self.assertEqual(len(c.unknown()), 1)

    def test_hard_timeout_reasserts_idempotent_write_then_converges(self):
        """Provider abandoned the write; silence alone cannot tell us that.
        Re-asserting the absolute desired capacity is safe and must converge."""
        p = Provider(
            configs={("EXPAND", 1): ProviderConfig(intended_wait=99, late=0,
                                                    hard_timeout=3, once=True)},
            default=ProviderConfig(intended_wait=1, late=0),
        )
        p.seed_resource("h", 1, 4)
        c = Controller(p, Strategy.WAIT, timeout=2, reassert_after=3)
        c.declare("h", 9)
        c.reconcile()
        for _ in range(12):
            p.advance(1)
            c.reconcile()
        self.assertEqual(p.effective("h").capacity, 9)
        self.assertTrue(any(e.kind == "reassert" for e in c.journal))
        # the re-assertion used the current desired spec, and never repeated the
        # abandoned op id
        self.assertEqual(len([i for i in c.intents() if i.kind is OpKind.EXPAND]), 2)

    def test_reassertion_never_retries_create_or_delete(self):
        p = Provider(
            configs={("CREATE", 1): ProviderConfig(intended_wait=99, late=0, hard_timeout=3)},
            default=ProviderConfig(intended_wait=1, late=0),
        )
        c = Controller(p, Strategy.WAIT, timeout=2, reassert_after=2)
        c.declare("c", 4)
        c.reconcile()
        for _ in range(10):
            p.advance(1)
            c.reconcile()
        self.assertEqual(len(c.intents()), 1, "CREATE must not be re-asserted blindly")
        p = Provider(
            configs={("CREATE", 1): ProviderConfig(intended_wait=3, late=-1)},
            default=ProviderConfig(intended_wait=1, late=0),
        )
        c = Controller(p, Strategy.WAIT, timeout=1)
        c.declare("w", 6)
        c.reconcile()
        p.advance(3)
        c.reconcile()
        self.assertEqual(c.unknown(), (), "visible effect must resolve the intent")
        self.assertEqual(p.effective("w").capacity, 6)


if __name__ == "__main__":
    unittest.main()
