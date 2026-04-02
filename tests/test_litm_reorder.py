"""Tests for litm-reorder package."""

from litm_reorder import sandwich_reorder


class TestSandwichReorder:
    def test_empty(self):
        assert sandwich_reorder([]) == []

    def test_single_item(self):
        assert sandwich_reorder(["a"]) == ["a"]

    def test_two_items(self):
        assert sandwich_reorder(["a", "b"]) == ["a", "b"]

    def test_three_items(self):
        # [0, 1, 2] → pos 0=rank0, pos 2=rank1, pos 1=rank2
        result = sandwich_reorder([0, 1, 2])
        assert result[0] == 0   # best at start
        assert result[-1] == 1  # 2nd best at end
        assert result[1] == 2   # worst in middle

    def test_five_items(self):
        result = sandwich_reorder(["best", "2nd", "3rd", "4th", "5th"])
        # Even ranks (0,2,4) fill from left: best, 3rd, 5th
        # Odd ranks (1,3) fill from right: 2nd, 4th
        assert result[0] == "best"
        assert result[-1] == "2nd"
        assert result[1] == "3rd"
        assert result[-2] == "4th"
        assert result[2] == "5th"

    def test_six_items(self):
        items = list(range(6))  # [0, 1, 2, 3, 4, 5]
        result = sandwich_reorder(items)
        # Left (even ranks): 0, 2, 4
        # Right (odd ranks reversed): 1, 3, 5
        assert result[0] == 0  # best at start
        assert result[-1] == 1  # 2nd best at end
        assert result[1] == 2
        assert result[-2] == 3
        assert result[2] == 4
        assert result[3] == 5  # middle: weakest

    def test_best_at_edges(self):
        """The two best items should always be at position 0 and N-1."""
        for n in range(3, 20):
            items = list(range(n))
            result = sandwich_reorder(items)
            assert result[0] == 0, f"n={n}: best not at start"
            assert result[-1] == 1, f"n={n}: 2nd best not at end"

    def test_worst_in_middle(self):
        """The worst item should be near the centre."""
        items = list(range(10))
        result = sandwich_reorder(items)
        worst_pos = result.index(9)
        # Should be in the middle third (positions 3-6 for 10 items)
        assert 3 <= worst_pos <= 6

    def test_preserves_all_items(self):
        """No items lost or duplicated."""
        for n in range(0, 15):
            items = list(range(n))
            result = sandwich_reorder(items)
            assert sorted(result) == items

    def test_length_preserved(self):
        for n in range(0, 15):
            items = list(range(n))
            assert len(sandwich_reorder(items)) == n

    def test_works_with_any_type(self):
        """Should work with strings, dicts, or any type."""
        chunks = [{"id": i, "score": 1.0 - i * 0.1} for i in range(5)]
        result = sandwich_reorder(chunks)
        assert len(result) == 5
        assert result[0]["id"] == 0
        assert result[-1]["id"] == 1

    def test_does_not_mutate_input(self):
        items = [1, 2, 3, 4, 5]
        original = items.copy()
        sandwich_reorder(items)
        assert items == original

    def test_large_list(self):
        """Smoke test with 60 items (typical RAG chunk count)."""
        items = list(range(60))
        result = sandwich_reorder(items)
        assert len(result) == 60
        assert set(result) == set(range(60))
        assert result[0] == 0
        assert result[-1] == 1
