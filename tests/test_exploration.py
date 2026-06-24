"""Tests for the modular dataset exploration classes.

Covers:
  - DatasetLoader
  - MobileActionsAnalyzer
  - GlaiveAnalyzer
  - HermesAnalyzer
  - CandidateFinder
  - CoverageAuditor
"""

from collections import Counter
from pathlib import Path

from datasets import Dataset

from src.exploration.analyzer import (
    CandidateFinder,
    CoverageAuditor,
    DistributionAnalyzer,
    GlaiveAnalyzer,
    HermesAnalyzer,
    MobileActionsAnalyzer,
)


class TestExplorationAnalyzers:
    """Tests scanning logic of individual analyzers."""

    def test_mobile_actions_analyzer(self, sample_mobile_rows) -> None:
        """Verifies that MobileActionsAnalyzer extracts correct schemas and turns."""
        ds = Dataset.from_list(sample_mobile_rows)
        analyzer = MobileActionsAnalyzer()
        stats = analyzer.analyze(ds)

        assert stats.total_rows == 1
        assert "send_email" in stats.unique_fns
        assert "body" in stats.unique_params
        assert stats.turns_dist[1] == 1

    def test_glaive_analyzer(self, sample_glaive_rows) -> None:
        """Verifies that GlaiveAnalyzer extracts correct schemas and turns."""
        ds = Dataset.from_list(sample_glaive_rows)
        analyzer = GlaiveAnalyzer()
        stats = analyzer.analyze(ds)

        assert stats.total_rows == 1
        assert "get_weather" in stats.unique_fns
        assert "location" in stats.unique_params
        assert stats.turns_dist[1] == 1

    def test_hermes_analyzer(self, sample_hermes_rows) -> None:
        """Verifies that HermesAnalyzer extracts correct schemas and turns."""
        ds = Dataset.from_list(sample_hermes_rows)
        analyzer = HermesAnalyzer()
        stats = analyzer.analyze(ds)

        assert stats.total_rows == 1
        assert "navigate_to" in stats.unique_fns
        assert "destination" in stats.unique_params
        assert stats.turns_dist[1] == 1


class TestCandidateFinder:
    """Tests the CandidateFinder logic."""

    def test_candidate_finder_counts(self, sample_glaive_rows, sample_hermes_rows) -> None:
        """Verifies candidate finder registers correct counts and descriptions."""
        finder = CandidateFinder()
        glaive_ds = Dataset.from_list(sample_glaive_rows)
        hermes_ds = Dataset.from_list(sample_hermes_rows)

        finder.scan_glaive(glaive_ds)
        finder.scan_hermes(hermes_ds)

        assert finder.fn_counts["get_weather"] == 1
        assert finder.fn_counts["navigate_to"] == 1
        assert "location" in finder.fn_params["get_weather"]
        assert "destination" in finder.fn_params["navigate_to"]

        # Test get_ranked_candidates
        candidates = finder.get_ranked_candidates(10, frozenset(["location"]))
        assert len(candidates) == 2
        # 'navigate_to' should have 'destination' as a new param, since 'location' is existing
        nav_cand = next(c for c in candidates if c["Function"] == "navigate_to")
        assert nav_cand["New Params Count"] == 1
        assert nav_cand["New Parameters"] == "destination"


class TestCoverageAuditor:
    """Tests the CoverageAuditor logic."""

    def test_coverage_auditor(self, sample_glaive_rows, sample_hermes_rows) -> None:
        """Verifies coverage auditor tallies called functions correctly."""
        auditor = CoverageAuditor()
        glaive_ds = Dataset.from_list(sample_glaive_rows)
        hermes_ds = Dataset.from_list(sample_hermes_rows)

        called_fns = Counter()
        auditor.audit_glaive(glaive_ds, called_fns)
        auditor.audit_hermes(hermes_ds, called_fns)

        assert called_fns["get_weather"] == 1
        assert called_fns["navigate_to"] == 1

        # Test audit_summary
        total, mapped, hit_rate, mapped_list, unmapped_list = auditor.audit_summary(called_fns)
        assert total == 2
        # navigate_to maps to ('start', 'map') in schema mapping,
        # get_weather to ('search', 'weather')
        assert mapped == 2
        assert hit_rate == 100.0
        assert len(mapped_list) == 2
        assert len(unmapped_list) == 0


class TestDistributionAnalyzer:
    """Tests the DistributionAnalyzer logic."""

    def test_parse_call_details(self) -> None:
        """Verifies that completion strings are parsed accurately into verb and active params."""
        analyzer = DistributionAnalyzer(Path("."))
        completion = "call:send{destination:alice@example.com,subject:Hello,body:None}"
        verb, params = analyzer.parse_call_details(completion)

        assert verb == "send"
        assert "destination" in params
        assert "subject" in params
        assert "body" not in params  # None parameters should be filtered out

    def test_distribution_analyzer_scan(self, tmp_path) -> None:
        """Verifies parsing and analysis over mock file records."""
        analyzer = DistributionAnalyzer(Path("."))
        mock_file = tmp_path / "mock_train.jsonl"
        with open(mock_file, "w", encoding="utf-8") as f:
            f.write('{"completion": "call:create{kind:alarm,datetime:12345}"}\n')
            f.write('{"completion": "call:send{destination:bob@example.com}"}\n')

        verb_counts, param_counts, total = analyzer.analyze(mock_file)

        assert total == 2
        assert verb_counts["create"] == 1
        assert verb_counts["send"] == 1
        assert param_counts["kind"] == 1
        assert param_counts["destination"] == 1
