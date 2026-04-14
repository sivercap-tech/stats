import unittest

from youtube_migration_parser import (
    SearchPageMetrics,
    build_search_plan,
    compute_page_productivity_stats,
    should_continue_pagination,
    slice_time_window,
)


class ComputePageProductivityStatsTests(unittest.TestCase):
    def test_all_new_page(self) -> None:
        metrics = compute_page_productivity_stats(
            ["a", "b", "c"],
            excluded_video_ids=set(),
            branch_seen_video_ids=set(),
        )
        self.assertEqual(metrics.results_count, 3)
        self.assertEqual(metrics.new_unique_count, 3)
        self.assertEqual(metrics.duplicate_count, 0)
        self.assertEqual(metrics.duplicate_ratio, 0.0)
        self.assertEqual(metrics.relevant_count_after_filter, 3)

    def test_all_duplicate_page(self) -> None:
        metrics = compute_page_productivity_stats(
            ["a", "a", "b"],
            excluded_video_ids=set(),
            branch_seen_video_ids={"a", "b"},
        )
        self.assertEqual(metrics.new_unique_count, 0)
        self.assertEqual(metrics.duplicate_count, 3)
        self.assertEqual(metrics.duplicate_ratio, 1.0)

    def test_mixed_page(self) -> None:
        metrics = compute_page_productivity_stats(
            ["a", "b", "b", "c"],
            excluded_video_ids=set(),
            branch_seen_video_ids={"a"},
        )
        self.assertEqual(metrics.results_count, 4)
        self.assertEqual(metrics.new_unique_count, 2)
        self.assertEqual(metrics.duplicate_count, 2)
        self.assertEqual(metrics.duplicate_ratio, 0.5)

    def test_exclusion_filtered_page(self) -> None:
        metrics = compute_page_productivity_stats(
            ["a", "b", "c"],
            excluded_video_ids={"b", "c"},
            branch_seen_video_ids=set(),
        )
        self.assertEqual(metrics.new_unique_count, 1)
        self.assertEqual(metrics.duplicate_count, 2)
        self.assertEqual(metrics.relevant_count_after_filter, 1)


class ShouldContinuePaginationTests(unittest.TestCase):
    def test_page_one_zero_new_unique_stops(self) -> None:
        metrics = SearchPageMetrics(10, 0, 10, 1.0, 0)
        self.assertEqual(
            should_continue_pagination(1, metrics, 5, 0.9),
            (False, "page1_zero_new_unique"),
        )

    def test_page_one_low_unique_high_duplicate_ratio_stops(self) -> None:
        metrics = SearchPageMetrics(10, 2, 8, 0.9, 2)
        self.assertEqual(
            should_continue_pagination(1, metrics, 5, 0.9),
            (False, "page1_low_new_unique_high_duplicate_ratio"),
        )

    def test_page_one_productive_continues(self) -> None:
        metrics = SearchPageMetrics(10, 6, 4, 0.4, 10)
        self.assertEqual(
            should_continue_pagination(1, metrics, 5, 0.9),
            (True, "page1_productive"),
        )

    def test_page_two_productive_continues(self) -> None:
        metrics = SearchPageMetrics(10, 5, 5, 0.5, 10)
        self.assertEqual(
            should_continue_pagination(2, metrics, 5, 0.9),
            (True, "pageN_productive"),
        )

    def test_page_two_unproductive_stops(self) -> None:
        metrics = SearchPageMetrics(10, 3, 7, 0.7, 10)
        self.assertEqual(
            should_continue_pagination(2, metrics, 5, 0.9),
            (False, "pageN_low_productivity"),
        )


class SliceTimeWindowTests(unittest.TestCase):
    def test_none_returns_single_window(self) -> None:
        windows = slice_time_window("2020-01-01T00:00:00Z", "2020-12-31T23:59:59Z", "none")
        self.assertEqual(len(windows), 1)

    def test_year_slice(self) -> None:
        windows = slice_time_window("2019-01-01T00:00:00Z", "2020-12-31T23:59:59Z", "year")
        self.assertEqual([window.label for window in windows], ["2019", "2020"])

    def test_quarter_slice(self) -> None:
        windows = slice_time_window("2020-01-01T00:00:00Z", "2020-12-31T23:59:59Z", "quarter")
        self.assertEqual([window.label for window in windows], ["2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4"])

    def test_month_slice(self) -> None:
        windows = slice_time_window("2020-01-01T00:00:00Z", "2020-03-31T23:59:59Z", "month")
        self.assertEqual([window.label for window in windows], ["2020-01", "2020-02", "2020-03"])

    def test_cross_year_bounds(self) -> None:
        windows = slice_time_window("2019-12-15T00:00:00Z", "2020-02-10T23:59:59Z", "month")
        self.assertEqual([window.label for window in windows], ["2019-12", "2020-01", "2020-02"])


class SearchPlanTests(unittest.TestCase):
    def test_branch_deduping(self) -> None:
        plan = build_search_plan(
            queries=["мигранты в россии", "мигранты в россии"],
            search_orders=["date", "date"],
            published_after="2020-01-01T00:00:00Z",
            published_before="2020-12-31T23:59:59Z",
            time_slice_mode="year",
        )
        keys = [branch.branch_key for branch in plan]
        self.assertEqual(len(keys), len(set(keys)))

    def test_dry_run_search_plan_builds_without_api(self) -> None:
        plan = build_search_plan(
            queries=["мигранты в россии"],
            search_orders=["date", "relevance"],
            published_after="2020-01-01T00:00:00Z",
            published_before="2020-12-31T23:59:59Z",
            time_slice_mode="quarter",
        )
        self.assertEqual(len(plan), 8)
        self.assertTrue(all(branch.source == "seed" for branch in plan))


if __name__ == "__main__":
    unittest.main()
