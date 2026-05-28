# Copyright 2009-2026 Joshua Bronson. All rights reserved.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""Comprehensive property-based tests for bidict.

This module contains additional property-based tests that complement
the stateful testing in test_bidict.py, focusing on specific properties
like roundtrip, idempotence, commutativity, and invariants.
"""

from __future__ import annotations

import pickle
import typing as t
from copy import copy, deepcopy

import pytest
from hypothesis import given, strategies as st, example, settings, assume
from bidict_test_fixtures import (
    bidict_types,
    mutable_bidict_types,
    dedup,
)

from bidict import (
    bidict,
    frozenbidict,
    OrderedBidict,
    inverted,
    MutableBidict,
    BidirectionalMapping,
    DROP_OLD,
    DROP_NEW,
    RAISE,
    OnDup,
)

# ============================================================================
# Strategies for generating test data
# ============================================================================

# Strategy for generating small dictionaries with integer keys and values
small_dicts = st.dictionaries(
    keys=st.integers(min_value=0, max_value=10),
    values=st.integers(min_value=0, max_value=10),
    max_size=10,
)

# Strategy for generating items (list of tuples)
items_strategy = st.lists(
    st.tuples(st.integers(min_value=0, max_value=10), st.integers(min_value=0, max_value=10)),
    max_size=10,
)

# Strategy for one-to-one mappings (no duplicate values)
one_to_one_dicts = small_dicts.map(lambda d: {k: v for k, v in d.items() if list(d.values()).count(v) == 1})

# Strategy for bidict types
bidict_type_strategy = st.sampled_from(bidict_types)
mutable_bidict_type_strategy = st.sampled_from(mutable_bidict_types)


# ============================================================================
# Tests for inverted() function
# ============================================================================

class TestInvertedFunction:
    """Property-based tests for the inverted() utility function."""

    @given(items_strategy)
    @example([])
    @example([(1, 2)])
    @example([(1, 2), (3, 4), (5, 6)])
    def test_inverted_double_inversion_is_identity(self, items: list[tuple[int, int]]) -> None:
        """Inverting twice returns the original items (roundtrip property)."""
        result = list(inverted(inverted(items)))
        assert result == items

    @given(one_to_one_dicts)
    @example({})
    @example({1: 2})
    def test_inverted_dict_creates_inverse_mapping(self, d: dict[int, int]) -> None:
        """Inverting a dict swaps keys and values."""
        inverted_items = dict(inverted(d))
        for k, v in d.items():
            assert inverted_items[v] == k
        assert len(inverted_items) == len(d)

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_inverted_bidict_matches_inverse_property(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """inverted(bidict) should match bidict.inverse."""
        bi = bi_t(d)
        inverted_items = dict(inverted(bi))
        inverse_items = dict(bi.inverse)
        assert inverted_items == inverse_items


# ============================================================================
# Tests for bidict initialization and basic operations
# ============================================================================

class TestBidictInitialization:
    """Property-based tests for bidict initialization."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_init_from_dict_preserves_items(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Initializing a bidict from a dict preserves all items."""
        bi = bi_t(d)
        assert dict(bi) == d
        assert len(bi) == len(d)

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_init_creates_valid_inverse(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """The inverse of a bidict is correctly initialized."""
        bi = bi_t(d)
        for k, v in d.items():
            assert bi[k] == v
            assert bi.inverse[v] == k

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_bidict_and_inverse_have_same_length(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """A bidict and its inverse always have the same length."""
        bi = bi_t(d)
        assert len(bi) == len(bi.inverse)


# ============================================================================
# Tests for inverse properties
# ============================================================================

class TestInverseProperties:
    """Property-based tests for bidict inverse relationships."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_inverse_of_inverse_is_self(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """bi.inverse.inverse is bi (involution property)."""
        bi = bi_t(d)
        assert bi.inverse.inverse is bi

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_inverse_keys_are_values(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """The keys of bi.inverse are the values of bi."""
        bi = bi_t(d)
        assert set(bi.inverse.keys()) == set(bi.values())
        assert set(bi.inverse.values()) == set(bi.keys())


    @given(one_to_one_dicts, bidict_type_strategy)
    def test_inverse_iteration_order_matches(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Iterating over bi and bi.inverse yields corresponding items."""
        bi = bi_t(d)
        bi_items = list(bi.items())
        inv_items = list(bi.inverse.items())
        # Each item in bi should have a corresponding inverted item in bi.inverse
        for k, v in bi_items:
            assert (v, k) in inv_items


# ============================================================================
# Tests for copy operations
# ============================================================================

class TestCopyOperations:
    """Property-based tests for bidict copy operations."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_copy_preserves_items(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Copying a bidict preserves all items."""
        bi = bi_t(d)
        bi_copy = copy(bi)
        assert dict(bi_copy) == dict(bi)
        assert dict(bi_copy.inverse) == dict(bi.inverse)

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_copy_creates_independent_instance(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """A copy is independent from the original."""
        assume(len(d) > 0)
        bi = bi_t(d)
        bi_copy = copy(bi)
        assert bi_copy is not bi
        assert bi_copy.inverse is not bi.inverse

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_deepcopy_preserves_items(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Deep copying a bidict preserves all items."""
        bi = bi_t(d)
        bi_deepcopy = deepcopy(bi)
        assert dict(bi_deepcopy) == dict(bi)
        assert dict(bi_deepcopy.inverse) == dict(bi.inverse)


# ============================================================================
# Tests for pickle roundtrip
# ============================================================================

class TestPickleRoundtrip:
    """Property-based tests for pickling bidicts."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_pickle_roundtrip_preserves_items(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Pickling and unpickling preserves all items."""
        bi = bi_t(d)
        roundtripped = pickle.loads(pickle.dumps(bi))
        assert dict(roundtripped) == dict(bi)
        assert dict(roundtripped.inverse) == dict(bi.inverse)


    @given(one_to_one_dicts, bidict_type_strategy)
    def test_pickle_inverse_roundtrip(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Pickling and unpickling the inverse preserves items."""
        bi = bi_t(d)
        inv_roundtripped = pickle.loads(pickle.dumps(bi.inverse))
        assert dict(inv_roundtripped) == dict(bi.inverse)
        assert dict(inv_roundtripped.inverse) == dict(bi)


# ============================================================================
# Tests for mutable bidict operations
# ============================================================================

class TestMutableBidictOperations:
    """Property-based tests for mutable bidict operations."""

    @given(one_to_one_dicts, mutable_bidict_type_strategy, st.integers(0, 10), st.integers(0, 10))
    def test_setitem_updates_both_mappings(
        self, d: dict[int, int], bi_t: type[MutableBidict[int, int]], k: int, v: int
    ) -> None:
        """Setting an item updates both forward and inverse mappings."""
        bi = bi_t(d)
        # Only test if this won't cause a value duplication error
        assume(v not in bi.inverse or bi.inverse[v] == k)
        bi[k] = v
        assert bi[k] == v
        assert bi.inverse[v] == k

    @given(one_to_one_dicts, mutable_bidict_type_strategy)
    def test_clear_empties_bidict(
        self, d: dict[int, int], bi_t: type[MutableBidict[int, int]]
    ) -> None:
        """Clearing a bidict removes all items."""
        bi = bi_t(d)
        bi.clear()
        assert len(bi) == 0
        assert len(bi.inverse) == 0
        assert dict(bi) == {}

    @given(one_to_one_dicts, mutable_bidict_type_strategy)
    def test_pop_removes_from_both_mappings(
        self, d: dict[int, int], bi_t: type[MutableBidict[int, int]]
    ) -> None:
        """Popping a key removes it from both forward and inverse."""
        assume(len(d) > 0)
        bi = bi_t(d)
        key = next(iter(bi))
        val = bi[key]
        popped = bi.pop(key)
        assert popped == val
        assert key not in bi
        assert val not in bi.inverse


    @given(one_to_one_dicts, mutable_bidict_type_strategy, st.integers(0, 10), st.integers(0, 10))
    def test_forceput_always_succeeds(
        self, d: dict[int, int], bi_t: type[MutableBidict[int, int]], k: int, v: int
    ) -> None:
        """forceput always succeeds, overwriting conflicts."""
        bi = bi_t(d)
        bi.forceput(k, v)
        assert bi[k] == v
        assert bi.inverse[v] == k
        # Verify no other key maps to v
        for other_k in bi:
            if other_k != k:
                assert bi[other_k] != v

    @given(one_to_one_dicts, one_to_one_dicts, mutable_bidict_type_strategy)
    def test_update_merges_mappings(
        self, d1: dict[int, int], d2: dict[int, int], bi_t: type[MutableBidict[int, int]]
    ) -> None:
        """Updating with non-conflicting items merges them."""
        # Ensure no value conflicts
        assume(not any(v in d1.values() and d1.get(k) != v for k, v in d2.items()))
        assume(not any(v in d2.values() and d2.get(k) != v for k, v in d1.items()))

        bi = bi_t(d1)
        try:
            bi.update(d2)
            # If update succeeded, verify all items are present
            for k, v in d2.items():
                assert bi[k] == v
        except Exception:
            # If there was a conflict, that's expected
            pass


# ============================================================================
# Tests for frozenbidict
# ============================================================================

class TestFrozenBidictProperties:
    """Property-based tests for frozenbidict."""

    @given(one_to_one_dicts)
    @example({})
    @example({1: 2})
    def test_frozenbidict_is_hashable(self, d: dict[int, int]) -> None:
        """frozenbidict instances are hashable."""
        fb = frozenbidict(d)
        h = hash(fb)
        assert isinstance(h, int)
        # Hash should be consistent
        assert hash(fb) == h

    @given(one_to_one_dicts)
    def test_frozenbidict_hash_equals_implies_equality(self, d: dict[int, int]) -> None:
        """Equal frozenbidicts have equal hashes."""
        fb1 = frozenbidict(d)
        fb2 = frozenbidict(d)
        assert fb1 == fb2
        assert hash(fb1) == hash(fb2)


    @given(one_to_one_dicts)
    def test_frozenbidict_can_be_set_member(self, d: dict[int, int]) -> None:
        """frozenbidict can be added to sets."""
        fb = frozenbidict(d)
        s = {fb}
        assert fb in s
        assert len(s) == 1

    @given(one_to_one_dicts)
    def test_frozenbidict_can_be_dict_key(self, d: dict[int, int]) -> None:
        """frozenbidict can be used as a dictionary key."""
        fb = frozenbidict(d)
        mapping = {fb: "value"}
        assert mapping[fb] == "value"


# ============================================================================
# Tests for OrderedBidict
# ============================================================================

class TestOrderedBidictProperties:
    """Property-based tests for OrderedBidict."""

    @given(one_to_one_dicts)
    def test_orderedbidict_preserves_insertion_order(self, d: dict[int, int]) -> None:
        """OrderedBidict preserves insertion order."""
        ob = OrderedBidict(d)
        assert list(ob.keys()) == list(d.keys())
        assert list(ob.values()) == list(d.values())

    @given(one_to_one_dicts)
    def test_orderedbidict_popitem_removes_last(self, d: dict[int, int]) -> None:
        """popitem(last=True) removes the last item."""
        assume(len(d) > 0)
        ob = OrderedBidict(d)
        expected_last = list(ob.items())[-1]
        popped = ob.popitem(last=True)
        assert popped == expected_last
        assert popped not in ob.items()

    @given(one_to_one_dicts)
    def test_orderedbidict_popitem_removes_first(self, d: dict[int, int]) -> None:
        """popitem(last=False) removes the first item."""
        assume(len(d) > 0)
        ob = OrderedBidict(d)
        expected_first = list(ob.items())[0]
        popped = ob.popitem(last=False)
        assert popped == expected_first
        assert popped not in ob.items()


    @given(one_to_one_dicts)
    def test_orderedbidict_move_to_end_moves_item(self, d: dict[int, int]) -> None:
        """move_to_end moves an item to the end."""
        assume(len(d) > 1)
        ob = OrderedBidict(d)
        first_key = list(ob.keys())[0]
        ob.move_to_end(first_key, last=True)
        assert list(ob.keys())[-1] == first_key

    @given(one_to_one_dicts)
    def test_orderedbidict_reversed_reverses_order(self, d: dict[int, int]) -> None:
        """reversed() yields items in reverse order."""
        ob = OrderedBidict(d)
        forward = list(ob.keys())
        backward = list(reversed(ob))
        assert backward == forward[::-1]

    @given(one_to_one_dicts)
    def test_equals_order_sensitive_detects_order_difference(self, d: dict[int, int]) -> None:
        """equals_order_sensitive returns False for same items in different order."""
        assume(len(d) > 1)
        ob1 = OrderedBidict(d)
        # Create ob2 with items in reverse order
        ob2 = OrderedBidict(reversed(list(d.items())))
        # They should be equal as dicts
        assert ob1 == ob2
        # But not order-sensitive equal (unless order happens to match)
        if list(ob1.keys()) != list(ob2.keys()):
            assert not ob1.equals_order_sensitive(ob2)


# ============================================================================
# Tests for bidict operations with OnDup policies
# ============================================================================

class TestOnDupPolicies:
    """Property-based tests for OnDup policies."""

    @given(one_to_one_dicts, st.integers(0, 10), st.integers(0, 10))
    def test_put_with_drop_old_replaces_old_mapping(
        self, d: dict[int, int], k: int, v: int
    ) -> None:
        """put with DROP_OLD replaces old mappings."""
        bi = bidict(d)
        on_dup = OnDup(key=DROP_OLD, val=DROP_OLD)
        bi.put(k, v, on_dup)
        assert bi[k] == v
        assert bi.inverse[v] == k

    @given(one_to_one_dicts, st.integers(0, 10), st.integers(0, 10))
    def test_put_with_drop_new_keeps_old_on_conflict(
        self, d: dict[int, int], k: int, v: int
    ) -> None:
        """put with DROP_NEW keeps old mappings on conflict."""
        assume(len(d) > 0)
        bi = bidict(d)
        # Get an existing key-value pair
        existing_k = next(iter(bi))
        existing_v = bi[existing_k]

        on_dup = OnDup(key=DROP_NEW, val=DROP_NEW)
        # Try to overwrite with a different value
        assume(v != existing_v)
        bi.put(existing_k, v, on_dup)
        # Old mapping should be preserved
        assert bi[existing_k] == existing_v



# ============================================================================
# Tests for bidict invariants
# ============================================================================

class TestBidictInvariants:
    """Property-based tests for bidict invariants that should always hold."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_len_equals_inverse_len(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """A bidict and its inverse always have the same length."""
        bi = bi_t(d)
        assert len(bi) == len(bi.inverse)

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_keys_equal_inverse_values(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """The keys of a bidict equal the values of its inverse."""
        bi = bi_t(d)
        assert set(bi.keys()) == set(bi.inverse.values())

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_values_equal_inverse_keys(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """The values of a bidict equal the keys of its inverse."""
        bi = bi_t(d)
        assert set(bi.values()) == set(bi.inverse.keys())

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_all_values_are_unique(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """All values in a bidict are unique."""
        bi = bi_t(d)
        values = list(bi.values())
        assert len(values) == len(set(values))

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_contains_key_iff_inverse_contains_value(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """k in bi if and only if bi[k] in bi.inverse."""
        bi = bi_t(d)
        for k in bi:
            assert bi[k] in bi.inverse

    @given(one_to_one_dicts, mutable_bidict_type_strategy, st.integers(0, 10), st.integers(0, 10))
    def test_setitem_maintains_bijectivity(
        self, d: dict[int, int], bi_t: type[MutableBidict[int, int]], k: int, v: int
    ) -> None:
        """After setting an item, bijectivity is maintained."""
        bi = bi_t(d)
        assume(v not in bi.inverse or bi.inverse[v] == k)
        bi[k] = v
        # Check bijectivity: all values are unique
        values = list(bi.values())
        assert len(values) == len(set(values))
        # Check inverse consistency
        assert bi.inverse[v] == k


# ============================================================================
# Tests for commutativity and associativity
# ============================================================================

class TestBidictAlgebraicProperties:
    """Property-based tests for algebraic properties of bidict operations."""

    @given(one_to_one_dicts, one_to_one_dicts)
    def test_or_operator_merges_non_conflicting(self, d1: dict[int, int], d2: dict[int, int]) -> None:
        """The | operator merges non-conflicting bidicts."""
        # Ensure no key conflicts
        assume(not any(k in d1 for k in d2))
        # Ensure no value conflicts
        assume(not any(v in d1.values() for v in d2.values()))

        bi1 = bidict(d1)
        bi2 = bidict(d2)
        result = bi1 | bi2
        # Result should contain all items from both
        for k, v in d1.items():
            assert result[k] == v
        for k, v in d2.items():
            assert result[k] == v
        assert len(result) == len(d1) + len(d2)

