from app.services.memory_intelligence_report_service import (
    MemoryIntelligenceReportService,
)


def test_report_classifies_all_finding_types():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "status": "completed",
            "comparisons": [
                {"type": "exact_duplicate", "confidence": 1.0},
                {"type": "semantic_duplicate", "confidence": 0.95},
                {"type": "conflict", "confidence": 0.85},
                {"type": "related", "confidence": 0.65},
            ],
        }
    )

    assert report["summary"]["exact_duplicates"] == 1
    assert report["summary"]["semantic_duplicates"] == 1
    assert report["summary"]["conflicts"] == 1
    assert report["summary"]["related_distinct"] == 1
    assert len(report["findings"]) == 4


def test_confidence_levels_are_assigned_correctly():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "conflict", "confidence": 0.95},
                {"type": "conflict", "confidence": 0.75},
                {"type": "conflict", "confidence": 0.40},
            ]
        }
    )

    levels = [finding["confidence_level"] for finding in report["findings"]]

    assert levels == ["high", "medium", "low"]


def test_confidence_is_clamped_to_valid_range():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "conflict", "confidence": 1.8},
                {"type": "conflict", "confidence": -0.5},
            ]
        }
    )

    confidences = [finding["confidence"] for finding in report["findings"]]

    assert confidences == [1.0, 0.0]


def test_conflict_produces_correction_review_proposal():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.93,
                    "memory_a": {"id": 1, "content": "Lives in Kolkata"},
                    "memory_b": {"id": 2, "content": "Lives in Asansol"},
                }
            ]
        }
    )

    finding = report["findings"][0]

    assert finding["proposal"]["action"] == "review_for_correction"
    assert finding["proposal"]["requires_user_approval"] is True
    assert len(report["recommendations"]) == 1


def test_high_confidence_semantic_duplicate_proposes_review():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "semantic_duplicate", "confidence": 0.96}
            ]
        }
    )

    assert report["findings"][0]["proposal"]["action"] == (
        "review_for_consolidation"
    )


def test_low_confidence_semantic_duplicate_proposes_manual_review():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "semantic_duplicate", "confidence": 0.72}
            ]
        }
    )

    assert report["findings"][0]["proposal"]["action"] == "manual_review"


def test_related_distinct_memories_are_not_proposed_for_consolidation():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "related", "confidence": 0.99}
            ]
        }
    )

    assert report["findings"][0]["proposal"] is None
    assert report["recommendations"] == []


def test_findings_are_prioritized_conflicts_first():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "related", "confidence": 0.99},
                {"type": "semantic_duplicate", "confidence": 0.98},
                {"type": "exact_duplicate", "confidence": 0.80},
                {"type": "conflict", "confidence": 0.75},
            ]
        }
    )

    categories = [finding["category"] for finding in report["findings"]]

    assert categories == [
        "conflict",
        "exact_duplicate",
        "semantic_duplicate",
        "related_distinct",
    ]


def test_unknown_or_invalid_comparisons_are_ignored():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "unknown_relationship", "confidence": 0.9},
                "not_a_dict",
                {},
            ]
        }
    )

    assert report["findings"] == []
    assert report["summary"]["actionable_proposals"] == 0


def test_report_is_explicitly_read_only():
    service = MemoryIntelligenceReportService()

    analysis = {
        "comparisons": [
            {"type": "exact_duplicate", "confidence": 1.0}
        ]
    }

    original = {
        "comparisons": [
            {"type": "exact_duplicate", "confidence": 1.0}
        ]
    }

    report = service.build_report(analysis)

    assert analysis == original
    assert report["read_only"] is True
    assert report["automatic_changes"] is False
    assert "No memories were" in report["message"]


def test_empty_analysis_returns_clean_report():
    service = MemoryIntelligenceReportService()

    report = service.build_report({"comparisons": []})

    assert report["findings"] == []
    assert report["recommendations"] == []
    assert report["summary"]["exact_duplicates"] == 0
    assert report["read_only"] is True


def test_report_preserves_memory_references():
    service = MemoryIntelligenceReportService()

    memory_a = {"id": "mem-1", "content": "Example A"}
    memory_b = {"id": "mem-2", "content": "Example B"}

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.9,
                    "memory_a": memory_a,
                    "memory_b": memory_b,
                }
            ]
        }
    )

    finding = report["findings"][0]

    assert finding["memory_a"] == memory_a
    assert finding["memory_b"] == memory_b


def test_custom_explanation_is_preserved():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.9,
                    "explanation": "The stored values disagree.",
                }
            ]
        }
    )

    assert report["findings"][0]["explanation"] == (
        "The stored values disagree."
    )


def test_readable_report_contains_summary_and_safety_notice():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {"type": "exact_duplicate", "confidence": 1.0}
            ]
        }
    )

    assert "NOVARA_AI Memory Intelligence Audit" in report["message"]
    assert "Exact duplicates: 1" in report["message"]
    assert "read-only" in report["message"]
    assert "explicit approval" in report["message"]


def test_semantic_confidence_boundary_is_respected():
    service = MemoryIntelligenceReportService()

    high = service._proposal("semantic_duplicate", 0.90)
    medium = service._proposal("semantic_duplicate", 0.89)

    assert high["action"] == "review_for_consolidation"
    assert medium["action"] == "manual_review"


def test_analysis_without_comparisons_is_supported():
    service = MemoryIntelligenceReportService()

    report = service.build_report({"status": "completed"})

    assert report["status"] == "completed"
    assert report["findings"] == []
    assert report["summary"]["actionable_proposals"] == 0
