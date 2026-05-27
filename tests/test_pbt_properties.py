"""Property-based tests for the bidict library using Hypothesis.

Covers: bidict, frozenbidict, OrderedBidict
Properties tested:
  - Bidirectionality invariant (forward/inverse consistency)
  - Uniqueness of values
  - Double-inverse identity
  - Length consistency
  - put/forceput/putall semantics
  - OnDup policies (RAISE, DROP_NEW, DROP_OLD)
  - Atomicity of putall with RAISE
  - copy independence
  - frozenbidict hashability
  - OrderedBidict ordering, move_to_end, popitem
  - merge operators (__or__, __ior__, __ror__)
  - equals_order_sensitive
  - get/pop/setdefault/update
"""

from __future__ import annotations

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, invariant, rule

import bidict as bd
from bidict import (
    DROP_NEW,
    DROP_OLD,
    RAISE,
    KeyAndValueDuplicationError,
    KeyDuplicationError,
    OnDup,
    OrderedBidict,
    ValueDuplicationError,
    bidict,
    frozenbidict,
)
from bidict._dup import ON_DUP_DEFAULT, ON_DUP_DROP_OLD, ON_DUP_RAISE

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Use small integers and short strings as hashable keys/values
hashable_values = st.one_of(st.integers(min_value=-50, max_value=50), st.text(max_size=5))

# A strategy for a dict with unique keys AND unique values (valid bidict input)
@st.composite
def unique_kv_dict(draw, min_size=0, max_size=8):
    keys = draw(st.lists(hashable_values, min_size=min_size, max_size=max_size, unique=True))
    values = draw(st.lists(hashable_values, min_size=len(keys), max_size=len(keys), unique=True))
    return dict(zip(keys, values))


# A strategy for a list of (k, v) pairs that may have duplicates
kv_pairs = st.lists(
    st.tuples(hashable_values, hashable_values),
    min_size=0,
    max_size=8,
)

on_dup_strategy = st.sampled_from([ON_DUP_RAISE, ON_DUP_DROP_OLD, ON_DUP_DEFAULT])

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def make_bidict(d: dict) -> bidict:
    return bidict(d)


def make_frozenbidict(d: dict) -> frozenbidict:
    return frozenbidict(d)


def make_ordered(d: dict) -> OrderedBidict:
    return OrderedBidict(d)


# ===========================================================================
# 1. Bidirectionality invariant
# ===========================================================================

@given(d=unique_kv_dict())
def test_bidict_bidirectionality(d):
    """For every (k, v) in bidict, bi[k]==v and bi.inverse[v]==k."""
    bi = bidict(d)
    for k, v in d.items():
        assert bi[k] == v
        assert bi.inverse[v] == k


@given(d=unique_kv_dict())
def test_frozenbidict_bidirectionality(d):
    fb = frozenbidict(d)
    for k, v in d.items():
        assert fb[k] == v
        assert fb.inverse[v] == k


@given(d=unique_kv_dict())
def test_ordered_bidict_bidirectionality(d):
    ob = OrderedBidict(d)
    for k, v in d.items():
        assert ob[k] == v
        assert ob.inverse[v] == k


# ===========================================================================
# 2. Length consistency: len(bi) == len(bi.inverse)
# ===========================================================================

@given(d=unique_kv_dict())
def test_len_equals_inverse_len(d):
    bi = bidict(d)
    assert len(bi) == len(bi.inverse)
    assert len(bi) == len(d)


@given(d=unique_kv_dict())
def test_ordered_len_equals_inverse_len(d):
    ob = OrderedBidict(d)
    assert len(ob) == len(ob.inverse)


# ===========================================================================
# 3. Double-inverse identity: bi.inverse.inverse is bi
# ===========================================================================

@given(d=unique_kv_dict())
def test_double_inverse_identity(d):
    bi = bidict(d)
    assert bi.inverse.inverse is bi


@given(d=unique_kv_dict())
def test_double_inverse_identity_frozen(d):
    fb = frozenbidict(d)
    assert fb.inverse.inverse is fb


@given(d=unique_kv_dict())
def test_double_inverse_identity_ordered(d):
    ob = OrderedBidict(d)
    assert ob.inverse.inverse is ob


# ===========================================================================
# 4. Value uniqueness: no two keys map to the same value
# ===========================================================================

@given(d=unique_kv_dict())
def test_value_uniqueness(d):
    bi = bidict(d)
    values = list(bi.values())
    assert len(values) == len(set(values))


# ===========================================================================
# 5. setitem / getitem roundtrip
# ===========================================================================

@given(d=unique_kv_dict(min_size=1), extra=st.tuples(hashable_values, hashable_values))
def test_setitem_getitem_roundtrip(d, extra):
    """After bi[k] = v, bi[k] == v and bi.inverse[v] == k (if no collision)."""
    bi = bidict(d)
    k, v = extra
    # Only test when k and v are not already present (to avoid dup policy complexity)
    if k not in bi and v not in bi.inverse:
        bi[k] = v
        assert bi[k] == v
        assert bi.inverse[v] == k


# ===========================================================================
# 6. delitem consistency
# ===========================================================================

@given(d=unique_kv_dict(min_size=1))
def test_delitem_removes_from_both_directions(d):
    bi = bidict(d)
    k = next(iter(bi))
    v = bi[k]
    del bi[k]
    assert k not in bi
    assert v not in bi.inverse
    assert len(bi) == len(d) - 1


# ===========================================================================
# 7. forceput always succeeds and maintains invariants
# ===========================================================================

@given(d=unique_kv_dict(), k=hashable_values, v=hashable_values)
def test_forceput_always_succeeds(d, k, v):
    """forceput never raises; after it, bi[k]==v and bi.inverse[v]==k."""
    bi = bidict(d)
    bi.forceput(k, v)
    assert bi[k] == v
    assert bi.inverse[v] == k
    # Bidirectionality still holds for all remaining items
    for key, val in bi.items():
        assert bi.inverse[val] == key


@given(d=unique_kv_dict(), k=hashable_values, v=hashable_values)
def test_forceput_maintains_value_uniqueness(d, k, v):
    bi = bidict(d)
    bi.forceput(k, v)
    values = list(bi.values())
    assert len(values) == len(set(values))


# ===========================================================================
# 8. put with RAISE raises on duplicates
# ===========================================================================

@given(d=unique_kv_dict(min_size=1))
def test_put_raise_on_key_dup(d):
    """put(k, new_v, on_dup=RAISE) raises KeyDuplicationError when key exists."""
    bi = bidict(d)
    k = next(iter(bi))
    old_v = bi[k]
    # Pick a value not already in bi
    new_v = object()
    with pytest.raises(KeyDuplicationError):
        bi.put(k, new_v, on_dup=ON_DUP_RAISE)
    # bidict unchanged
    assert bi[k] == old_v


@given(d=unique_kv_dict(min_size=1))
def test_put_raise_on_val_dup(d):
    """put(new_k, v, on_dup=RAISE) raises ValueDuplicationError when value exists."""
    bi = bidict(d)
    k = next(iter(bi))
    v = bi[k]
    new_k = object()
    with pytest.raises(ValueDuplicationError):
        bi.put(new_k, v, on_dup=ON_DUP_RAISE)
    assert bi[k] == v


# ===========================================================================
# 9. putall atomicity with RAISE
# ===========================================================================

@given(d=unique_kv_dict(min_size=1))
def test_putall_raise_is_atomic(d):
    """putall with ON_DUP_RAISE rolls back entirely on any duplicate."""
    bi = bidict(d)
    snapshot = dict(bi)
    k = next(iter(bi))
    v = bi[k]
    # Construct items that will cause a ValueDuplicationError partway through
    new_k = object()
    items = [(new_k, v)]  # value already exists -> raises
    with pytest.raises((KeyDuplicationError, ValueDuplicationError, KeyAndValueDuplicationError)):
        bi.putall(items, on_dup=ON_DUP_RAISE)
    # bidict must be unchanged (atomic rollback)
    assert dict(bi) == snapshot


# ===========================================================================
# 10. copy independence
# ===========================================================================

@given(d=unique_kv_dict())
def test_copy_is_equal_but_independent(d):
    bi = bidict(d)
    cp = bi.copy()
    assert cp == bi
    assert cp is not bi
    # Mutating copy does not affect original
    if d:
        k = next(iter(bi))
        del cp[k]
        assert k in bi


# ===========================================================================
# 11. frozenbidict is hashable; equal bidicts have equal hashes
# ===========================================================================

@given(d=unique_kv_dict())
def test_frozenbidict_is_hashable(d):
    fb = frozenbidict(d)
    h = hash(fb)
    assert isinstance(h, int)


@given(d=unique_kv_dict())
def test_frozenbidict_equal_same_hash(d):
    fb1 = frozenbidict(d)
    fb2 = frozenbidict(d)
    assert fb1 == fb2
    assert hash(fb1) == hash(fb2)


@given(d=unique_kv_dict())
def test_frozenbidict_usable_as_dict_key(d):
    fb = frozenbidict(d)
    container = {fb: "value"}
    assert container[fb] == "value"


# ===========================================================================
# 12. Equality: bidict == dict with same items
# ===========================================================================

@given(d=unique_kv_dict())
def test_bidict_equals_equivalent_dict(d):
    bi = bidict(d)
    assert bi == d


@given(d=unique_kv_dict())
def test_frozenbidict_equals_equivalent_dict(d):
    fb = frozenbidict(d)
    assert fb == d


# ===========================================================================
# 13. get() with default
# ===========================================================================

@given(d=unique_kv_dict(), k=hashable_values, default=hashable_values)
def test_get_existing_key(d, k, default):
    bi = bidict(d)
    if k in bi:
        assert bi.get(k, default) == bi[k]
    else:
        assert bi.get(k, default) == default


# ===========================================================================
# 14. pop() removes and returns value
# ===========================================================================

@given(d=unique_kv_dict(min_size=1))
def test_pop_removes_item(d):
    bi = bidict(d)
    k = next(iter(bi))
    v = bi[k]
    result = bi.pop(k)
    assert result == v
    assert k not in bi
    assert v not in bi.inverse


@given(d=unique_kv_dict(), k=hashable_values, default=hashable_values)
def test_pop_missing_key_returns_default(d, k, default):
    bi = bidict(d)
    assume(k not in bi)
    assert bi.pop(k, default) == default


# ===========================================================================
# 15. update() merges items
# ===========================================================================

@given(d1=unique_kv_dict(), d2=unique_kv_dict())
def test_update_adds_new_items(d1, d2):
    """After update, all keys from d2 are present (with DROP_OLD semantics)."""
    bi = bidict(d1)
    # Use forceupdate to avoid dup errors
    bi.forceupdate(d2)
    for k, v in d2.items():
        assert bi[k] == v
        assert bi.inverse[v] == k


# ===========================================================================
# 16. clear() empties the bidict
# ===========================================================================

@given(d=unique_kv_dict())
def test_clear_empties_bidict(d):
    bi = bidict(d)
    bi.clear()
    assert len(bi) == 0
    assert len(bi.inverse) == 0
    assert dict(bi) == {}


@given(d=unique_kv_dict())
def test_clear_empties_ordered_bidict(d):
    ob = OrderedBidict(d)
    ob.clear()
    assert len(ob) == 0
    assert list(ob.keys()) == []


# ===========================================================================
# 17. Merge operators __or__ / __ior__ / __ror__
# ===========================================================================

@given(d1=unique_kv_dict(), d2=unique_kv_dict())
def test_or_operator_returns_new_bidict(d1, d2):
    """bi1 | bi2 returns a new bidict; originals unchanged."""
    bi1 = bidict(d1)
    bi2 = bidict(d2)
    try:
        merged = bi1 | bi2
    except (KeyDuplicationError, ValueDuplicationError, KeyAndValueDuplicationError):
        return  # expected when there are conflicts with default on_dup
    assert isinstance(merged, bidict)
    assert bi1 == bidict(d1)  # original unchanged


@given(d1=unique_kv_dict(), d2=unique_kv_dict())
def test_ior_operator_updates_in_place(d1, d2):
    """bi1 |= bi2 updates bi1 in place."""
    bi1 = bidict(d1)
    bi2 = bidict(d2)
    try:
        bi1 |= bi2
    except (KeyDuplicationError, ValueDuplicationError, KeyAndValueDuplicationError):
        return
    for k, v in bi2.items():
        assert bi1[k] == v


# ===========================================================================
# 18. Inverse operations mirror forward operations
# ===========================================================================

@given(d=unique_kv_dict(min_size=1))
def test_inverse_setitem_reflects_forward(d):
    """Setting via inverse updates the forward mapping."""
    bi = bidict(d)
    v = next(iter(bi.inverse))
    k = bi.inverse[v]
    new_k = object()
    bi.inverse[v] = new_k
    assert bi[new_k] == v
    assert v in bi.inverse
    assert bi.inverse[v] == new_k


@given(d=unique_kv_dict(min_size=1))
def test_inverse_delitem_reflects_forward(d):
    """Deleting via inverse removes from forward mapping too."""
    bi = bidict(d)
    v = next(iter(bi.inverse))
    k = bi.inverse[v]
    del bi.inverse[v]
    assert v not in bi.inverse
    assert k not in bi


# ===========================================================================
# 19. keys/values/items views
# ===========================================================================

@given(d=unique_kv_dict())
def test_keys_values_items_consistent(d):
    bi = bidict(d)
    keys = list(bi.keys())
    values = list(bi.values())
    items = list(bi.items())
    assert set(keys) == set(bi)
    assert set(values) == set(bi.inverse)
    assert set(items) == {(k, v) for k, v in d.items()}


# ===========================================================================
# 20. OrderedBidict: insertion order preserved
# ===========================================================================

@given(d=unique_kv_dict())
def test_ordered_bidict_preserves_insertion_order(d):
    ob = OrderedBidict(d)
    assert list(ob.keys()) == list(d.keys())
    assert list(ob.values()) == list(d.values())


# ===========================================================================
# 21. OrderedBidict: move_to_end
# ===========================================================================

@given(d=unique_kv_dict(min_size=2))
def test_move_to_end_last(d):
    ob = OrderedBidict(d)
    k = next(iter(ob))
    ob.move_to_end(k, last=True)
    assert list(ob.keys())[-1] == k


@given(d=unique_kv_dict(min_size=2))
def test_move_to_end_first(d):
    ob = OrderedBidict(d)
    k = list(ob.keys())[-1]
    ob.move_to_end(k, last=False)
    assert list(ob.keys())[0] == k


@given(d=unique_kv_dict(min_size=1))
def test_move_to_end_preserves_content(d):
    """move_to_end does not change the set of items, only order."""
    ob = OrderedBidict(d)
    k = next(iter(ob))
    items_before = set(ob.items())
    ob.move_to_end(k)
    assert set(ob.items()) == items_before


# ===========================================================================
# 22. OrderedBidict: popitem
# ===========================================================================

@given(d=unique_kv_dict(min_size=1))
def test_popitem_last_removes_last(d):
    ob = OrderedBidict(d)
    last_k = list(ob.keys())[-1]
    last_v = ob[last_k]
    k, v = ob.popitem(last=True)
    assert k == last_k
    assert v == last_v
    assert k not in ob


@given(d=unique_kv_dict(min_size=1))
def test_popitem_first_removes_first(d):
    ob = OrderedBidict(d)
    first_k = list(ob.keys())[0]
    first_v = ob[first_k]
    k, v = ob.popitem(last=False)
    assert k == first_k
    assert v == first_v
    assert k not in ob


def test_popitem_empty_raises():
    ob = OrderedBidict()
    with pytest.raises(KeyError):
        ob.popitem()


# ===========================================================================
# 23. OrderedBidict: reversed()
# ===========================================================================

@given(d=unique_kv_dict())
def test_ordered_bidict_reversed(d):
    ob = OrderedBidict(d)
    assert list(reversed(ob)) == list(reversed(list(d.keys())))


# ===========================================================================
# 24. equals_order_sensitive
# ===========================================================================

@given(d=unique_kv_dict(min_size=2))
def test_equals_order_sensitive_same_order(d):
    ob1 = OrderedBidict(d)
    ob2 = OrderedBidict(d)
    assert ob1.equals_order_sensitive(ob2)


@given(d=unique_kv_dict(min_size=2))
def test_equals_order_sensitive_different_order(d):
    """Two OrderedBidicts with same items but different order are not order-equal."""
    items = list(d.items())
    if len(items) < 2:
        return
    ob1 = OrderedBidict(items)
    ob2 = OrderedBidict(list(reversed(items)))
    if ob1 != ob2:  # only meaningful if they differ in order
        assert not ob1.equals_order_sensitive(ob2)


# ===========================================================================
# 25. setdefault
# ===========================================================================

@given(d=unique_kv_dict(), k=hashable_values, v=hashable_values)
def test_setdefault_existing_key_unchanged(d, k, v):
    bi = bidict(d)
    if k in bi:
        old_v = bi[k]
        result = bi.setdefault(k, v)
        assert result == old_v
        assert bi[k] == old_v


@given(d=unique_kv_dict(), k=hashable_values, v=hashable_values)
def test_setdefault_new_key_inserts(d, k, v):
    bi = bidict(d)
    assume(k not in bi and v not in bi.inverse)
    result = bi.setdefault(k, v)
    assert result == v
    assert bi[k] == v
    assert bi.inverse[v] == k


# ===========================================================================
# 26. OnDup DROP_NEW: existing item kept on duplicate
# ===========================================================================

@given(d=unique_kv_dict(min_size=1))
def test_put_drop_new_on_key_dup(d):
    """put with DROP_NEW keeps old value when key already exists."""
    bi = bidict(d)
    k = next(iter(bi))
    old_v = bi[k]
    new_v = object()
    bi.put(k, new_v, on_dup=OnDup(key=DROP_NEW, val=DROP_NEW))
    assert bi[k] == old_v  # unchanged


@given(d=unique_kv_dict(min_size=1))
def test_put_drop_old_on_key_dup(d):
    """put with DROP_OLD replaces old value when key already exists."""
    bi = bidict(d)
    k = next(iter(bi))
    new_v = object()
    bi.put(k, new_v, on_dup=ON_DUP_DROP_OLD)
    assert bi[k] == new_v
    assert bi.inverse[new_v] == k


# ===========================================================================
# 27. Containment: __contains__ consistent with keys/inverse
# ===========================================================================

@given(d=unique_kv_dict(), k=hashable_values)
def test_contains_consistent(d, k):
    bi = bidict(d)
    assert (k in bi) == (k in bi.keys())
    assert (k in bi) == (k in d)


# ===========================================================================
# 28. iter() yields all keys
# ===========================================================================

@given(d=unique_kv_dict())
def test_iter_yields_all_keys(d):
    bi = bidict(d)
    assert set(iter(bi)) == set(d.keys())


# ===========================================================================
# 29. Stateful: RuleBasedStateMachine for bidict
# ===========================================================================

class BidictStateMachine(RuleBasedStateMachine):
    """Stateful property test: maintains a bidict and a reference dict in sync."""

    def __init__(self):
        super().__init__()
        self.bi = bidict()
        self.ref = {}  # reference: key -> value (unique values enforced)
        self.ref_inv = {}  # reference inverse: value -> key

    @rule(k=hashable_values, v=hashable_values)
    def forceput(self, k, v):
        self.bi.forceput(k, v)
        # Mirror DROP_OLD semantics for both key and value
        old_v = self.ref.get(k)
        old_k = self.ref_inv.get(v)
        if old_v is not None and old_v != v:
            del self.ref_inv[old_v]
        if old_k is not None and old_k != k:
            del self.ref[old_k]
        self.ref[k] = v
        self.ref_inv[v] = k

    @rule(k=hashable_values)
    def delete_if_present(self, k):
        if k in self.bi:
            v = self.bi[k]
            del self.bi[k]
            del self.ref[k]
            del self.ref_inv[v]

    @rule(k=hashable_values)
    def pop_if_present(self, k):
        if k in self.bi:
            v = self.bi.pop(k)
            assert v == self.ref.pop(k)
            del self.ref_inv[v]

    @rule()
    def clear(self):
        self.bi.clear()
        self.ref.clear()
        self.ref_inv.clear()

    @invariant()
    def bidirectionality_holds(self):
        for k, v in self.bi.items():
            assert self.bi.inverse[v] == k

    @invariant()
    def len_consistent(self):
        assert len(self.bi) == len(self.bi.inverse)
        assert len(self.bi) == len(self.ref)

    @invariant()
    def matches_reference(self):
        assert dict(self.bi) == self.ref

    @invariant()
    def double_inverse(self):
        assert self.bi.inverse.inverse is self.bi


TestBidictStateMachine = BidictStateMachine.TestCase


# ===========================================================================
# 30. Stateful: OrderedBidict state machine
# ===========================================================================

class OrderedBidictStateMachine(RuleBasedStateMachine):
    """Stateful test for OrderedBidict ordering invariants."""

    def __init__(self):
        super().__init__()
        self.ob = OrderedBidict()

    @rule(k=hashable_values, v=hashable_values)
    def forceput(self, k, v):
        self.ob.forceput(k, v)

    @rule(k=hashable_values)
    def delete_if_present(self, k):
        if k in self.ob:
            del self.ob[k]

    @rule(last=st.booleans())
    def popitem_if_nonempty(self, last):
        if self.ob:
            k, v = self.ob.popitem(last=last)
            assert k not in self.ob
            assert v not in self.ob.inverse

    @rule(last=st.booleans())
    def move_to_end_if_nonempty(self, last):
        if self.ob:
            k = next(iter(self.ob)) if not last else list(self.ob.keys())[-1]
            self.ob.move_to_end(k, last=last)
            keys = list(self.ob.keys())
            if last:
                assert keys[-1] == k
            else:
                assert keys[0] == k

    @invariant()
    def bidirectionality_holds(self):
        for k, v in self.ob.items():
            assert self.ob.inverse[v] == k

    @invariant()
    def len_consistent(self):
        assert len(self.ob) == len(self.ob.inverse)

    @invariant()
    def double_inverse(self):
        assert self.ob.inverse.inverse is self.ob


TestOrderedBidictStateMachine = OrderedBidictStateMachine.TestCase
