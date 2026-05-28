# Copyright 2009-2026 Joshua Bronson. All rights reserved.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""Advanced property-based tests for bidict.

This module contains additional property-based tests focusing on:
- Edge cases and boundary conditions
- Complex interaction patterns
- Performance-related properties
- Error handling and exception safety
"""

from __future__ import annotations

import typing as t
from collections.abc import Mapping

import pytest
from hypothesis import given, strategies as st, example, assume, settings
from bidict_test_fixtures import bidict_types, mutable_bidict_types

from bidict import (
    bidict,
    frozenbidict,
    OrderedBidict,
    MutableBidict,
    BidirectionalMapping,
    DuplicationError,
    KeyDuplicationError,
    ValueDuplicationError,
    KeyAndValueDuplicationError,
    inverted,
    DROP_OLD,
    DROP_NEW,
    RAISE,
    OnDup,
)


# ============================================================================
# Strategies
# ============================================================================

small_dicts = st.dictionaries(
    keys=st.integers(min_value=0, max_value=10),
    values=st.integers(min_value=0, max_value=10),
    max_size=10,
)

one_to_one_dicts = small_dicts.map(lambda d: {k: v for k, v in d.items() if list(d.values()).count(v) == 1})

bidict_type_strategy = st.sampled_from(bidict_types)
mutable_bidict_type_strategy = st.sampled_from(mutable_bidict_types)


# ============================================================================
# Tests for edge cases
# ============================================================================

class TestEdgeCases:
    """Property-based tests for edge cases."""

    @given(bidict_type_strategy)
    def test_empty_bidict_properties(self, bi_t: type[BidirectionalMapping[int, int]]) -> None:
        """Empty bidicts have consistent properties."""
        bi = bi_t()
        assert len(bi) == 0
        assert len(bi.inverse) == 0
        assert list(bi.keys()) == []
        assert list(bi.values()) == []
        assert list(bi.items()) == []
        assert bi == {}
        assert bi.inverse == {}

    @given(bidict_type_strategy, st.integers(0, 10))
    def test_single_item_bidict(
        self, bi_t: type[BidirectionalMapping[int, int]], k: int
    ) -> None:
        """Single-item bidicts maintain all invariants."""
        v = k + 100  # Ensure k != v
        bi = bi_t({k: v})
        assert len(bi) == 1
        assert bi[k] == v
        assert bi.inverse[v] == k
        assert k in bi
        assert v in bi.inverse

    @given(mutable_bidict_type_strategy)
    def test_delitem_on_empty_raises(self, bi_t: type[MutableBidict[int, int]]) -> None:
        """Deleting from empty bidict raises KeyError."""
        bi = bi_t()
        with pytest.raises(KeyError):
            del bi[0]

    @given(one_to_one_dicts, mutable_bidict_type_strategy)
    def test_delitem_removes_from_both_sides(
        self, d: dict[int, int], bi_t: type[MutableBidict[int, int]]
    ) -> None:
        """Deleting an item removes it from both forward and inverse."""
        assume(len(d) > 0)
        bi = bi_t(d)
        k = next(iter(bi))
        v = bi[k]
        del bi[k]
        assert k not in bi
        assert v not in bi.inverse
        assert len(bi) == len(d) - 1



# ============================================================================
# Tests for exception safety (fail-clean guarantee)
# ============================================================================

class TestExceptionSafety:
    """Property-based tests for exception safety and fail-clean guarantees."""

    @given(one_to_one_dicts, st.integers(0, 10), st.integers(0, 10))
    def test_failed_setitem_leaves_bidict_unchanged(
        self, d: dict[int, int], new_k: int, dup_v: int
    ) -> None:
        """When setitem fails due to value duplication, bidict is unchanged."""
        assume(len(d) > 0)
        assume(dup_v in d.values())
        assume(new_k not in d)

        bi = bidict(d)
        original = dict(bi)
        original_inv = dict(bi.inverse)

        with pytest.raises(ValueDuplicationError):
            bi[new_k] = dup_v

        # Bidict should be unchanged
        assert dict(bi) == original
        assert dict(bi.inverse) == original_inv

    @given(one_to_one_dicts, st.lists(st.tuples(st.integers(0, 10), st.integers(0, 10)), min_size=2, max_size=5))
    def test_failed_update_leaves_bidict_unchanged(
        self, d: dict[int, int], new_items: list[tuple[int, int]]
    ) -> None:
        """When update fails, bidict is rolled back to original state."""
        # Create a scenario where update will fail
        assume(len(new_items) >= 2)
        # Make the last item have a duplicate value
        if len(d) > 0:
            dup_val = next(iter(d.values()))
            new_items[-1] = (999, dup_val)  # Use a key not in d
            assume(999 not in d)

        bi = bidict(d)
        original = dict(bi)
        original_inv = dict(bi.inverse)

        try:
            bi.update(new_items)
        except DuplicationError:
            # Bidict should be unchanged (fail-clean)
            assert dict(bi) == original
            assert dict(bi.inverse) == original_inv


# ============================================================================
# Tests for iteration consistency
# ============================================================================

class TestIterationConsistency:
    """Property-based tests for iteration consistency."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_keys_values_items_consistency(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """keys(), values(), and items() are mutually consistent."""
        bi = bi_t(d)
        keys = list(bi.keys())
        values = list(bi.values())
        items = list(bi.items())

        assert len(keys) == len(values) == len(items)
        for i, (k, v) in enumerate(items):
            assert keys[i] == k
            assert values[i] == v

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_iteration_equals_keys_iteration(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Iterating over bidict equals iterating over keys."""
        bi = bi_t(d)
        assert list(bi) == list(bi.keys())


    @given(one_to_one_dicts)
    def test_inverse_views_are_consistent(self, d: dict[int, int]) -> None:
        """Inverse views are consistent with forward views."""
        bi = bidict(d)
        # Keys of bi should equal values of bi.inverse
        assert set(bi.keys()) == set(bi.inverse.values())
        # Values of bi should equal keys of bi.inverse
        assert set(bi.values()) == set(bi.inverse.keys())


# ============================================================================
# Tests for containment operations
# ============================================================================

class TestContainmentOperations:
    """Property-based tests for containment checks."""

    @given(one_to_one_dicts, bidict_type_strategy, st.integers(0, 10))
    def test_contains_key_consistency(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]], k: int
    ) -> None:
        """Containment check is consistent with keys."""
        bi = bi_t(d)
        assert (k in bi) == (k in bi.keys())

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_all_keys_are_contained(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """All keys from initialization are contained in the bidict."""
        bi = bi_t(d)
        for k in d.keys():
            assert k in bi

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_all_values_contained_in_inverse(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """All values are contained in the inverse as keys."""
        bi = bi_t(d)
        for v in d.values():
            assert v in bi.inverse


# ============================================================================
# Tests for equality operations
# ============================================================================

class TestEqualityOperations:
    """Property-based tests for equality."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_bidict_equals_dict_with_same_items(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """A bidict equals a dict with the same items."""
        bi = bi_t(d)
        assert bi == d

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_equality_is_reflexive(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Equality is reflexive: bi == bi."""
        bi = bi_t(d)
        assert bi == bi

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_equality_is_symmetric(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Equality is symmetric: if bi1 == bi2, then bi2 == bi1."""
        bi1 = bi_t(d)
        bi2 = bi_t(d)
        assert bi1 == bi2
        assert bi2 == bi1



# ============================================================================
# Tests for putall and forceupdate
# ============================================================================

class TestBulkOperations:
    """Property-based tests for bulk operations."""

    @given(one_to_one_dicts, st.lists(st.tuples(st.integers(0, 10), st.integers(0, 10)), max_size=5))
    def test_forceupdate_always_succeeds(
        self, d: dict[int, int], new_items: list[tuple[int, int]]
    ) -> None:
        """forceupdate always succeeds, overwriting conflicts."""
        bi = bidict(d)
        bi.forceupdate(new_items)
        # forceupdate processes items in order, with later items overwriting earlier ones
        # Build the expected final state
        final_state = {}
        for k, v in new_items:
            # Remove any existing key that maps to v
            final_state = {fk: fv for fk, fv in final_state.items() if fv != v}
            # Remove any existing mapping for k
            if k in final_state:
                del final_state[k]
            # Add the new mapping
            final_state[k] = v

        # Check that all items in final_state are in bi
        for k, v in final_state.items():
            assert bi[k] == v
            assert bi.inverse[v] == k

    @given(one_to_one_dicts, one_to_one_dicts)
    def test_putall_with_drop_old_merges(
        self, d1: dict[int, int], d2: dict[int, int]
    ) -> None:
        """putall with DROP_OLD merges items, replacing conflicts."""
        bi = bidict(d1)
        on_dup = OnDup(key=DROP_OLD, val=DROP_OLD)
        bi.putall(d2.items(), on_dup)
        # All items from d2 should be present
        for k, v in d2.items():
            assert bi[k] == v


# ============================================================================
# Tests for views
# ============================================================================

class TestViews:
    """Property-based tests for bidict views."""

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_keys_view_length(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Keys view has correct length."""
        bi = bi_t(d)
        assert len(bi.keys()) == len(d)

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_values_view_length(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Values view has correct length."""
        bi = bi_t(d)
        assert len(bi.values()) == len(d)

    @given(one_to_one_dicts, bidict_type_strategy)
    def test_items_view_length(
        self, d: dict[int, int], bi_t: type[BidirectionalMapping[int, int]]
    ) -> None:
        """Items view has correct length."""
        bi = bi_t(d)
        assert len(bi.items()) == len(d)


# ============================================================================
# Tests for inverted() function with various inputs
# ============================================================================

class TestInvertedFunctionAdvanced:
    """Advanced property-based tests for inverted() function."""

    @given(st.lists(st.tuples(st.integers(), st.integers()), max_size=20))
    @example([])
    def test_inverted_preserves_length(self, items: list[tuple[int, int]]) -> None:
        """inverted() preserves the number of items."""
        inverted_items = list(inverted(items))
        assert len(inverted_items) == len(items)

    @given(one_to_one_dicts)
    def test_inverted_on_dict_swaps_all_pairs(self, d: dict[int, int]) -> None:
        """inverted() on a dict swaps all key-value pairs."""
        inverted_dict = dict(inverted(d))
        for k, v in d.items():
            assert inverted_dict[v] == k

    @given(one_to_one_dicts)
    def test_inverted_bidict_equals_inverse(self, d: dict[int, int]) -> None:
        """inverted(bidict) produces same result as bidict.inverse."""
        bi = bidict(d)
        inverted_items = set(inverted(bi))
        inverse_items = set(bi.inverse.items())
        assert inverted_items == inverse_items

