from app.services.memory_intelligence_report_service import (
    MemoryIntelligenceReportService,
)


def test_temporal_update_does_not_receive_direct_correction_proposal():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.99,
                    "temporal_update": True,
                    "memory_a": {"content": "Previously lived in Kolkata"},
                    "memory_b": {"content": "Now lives in Asansol"},
                }
            ]
        }
    )

    finding = report["findings"][0]

    assert finding["proposal"]["action"] == "review_context"
    assert "temporal ambiguity" in finding["explanation"]


def test_different_context_requires_context_review():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.98,
                    "different_context": True,
                }
            ]
        }
    )

    assert report["findings"][0]["proposal"]["action"] == "review_context"


def test_different_scope_is_not_assumed_to_be_a_conflict():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.99,
                    "same_scope": False,
                }
            ]
        }
    )

    assert report["findings"][0]["proposal"]["action"] == "review_context"


def test_low_confidence_conflict_requires_manual_review():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.84,
                }
            ]
        }
    )

    finding = report["findings"][0]

    assert finding["proposal"]["action"] == "manual_review"
    assert finding["proposal"]["requires_user_approval"] is True


def test_high_confidence_unambiguous_conflict_keeps_correction_review():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.95,
                }
            ]
        }
    )

    assert report["findings"][0]["proposal"]["action"] == (
        "review_for_correction"
    )


def test_temporal_flag_false_does_not_trigger_context_review():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.95,
                    "temporal_update": False,
                }
            ]
        }
    )

    assert report["findings"][0]["proposal"]["action"] == (
        "review_for_correction"
    )


def test_context_review_preserves_original_memory_references():
    service = MemoryIntelligenceReportService()

    first = {"id": "old", "content": "Previous information"}
    second = {"id": "new", "content": "Updated information"}

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "conflict",
                    "confidence": 0.99,
                    "superseded": True,
                    "memory_a": first,
                    "memory_b": second,
                }
            ]
        }
    )

    finding = report["findings"][0]

    assert finding["memory_a"] == first
    assert finding["memory_b"] == second
    assert finding["proposal"]["action"] == "review_context"


def test_contextual_semantic_duplicate_requires_context_review():
    service = MemoryIntelligenceReportService()

    report = service.build_report(
        {
            "comparisons": [
                {
                    "type": "semantic_duplicate",
                    "confidence": 0.99,
                    "context_ambiguous": True,
                }
            ]
        }
    )

    assert report["findings"][0]["proposal"]["action"] == "review_context"


def test_false_positive_safeguards_are_read_only():
    service = MemoryIntelligenceReportService()

    analysis = {
        "comparisons": [
            {
                "type": "conflict",
                "confidence": 0.99,
                "temporal_update": True,
            }
        ]
    }

    before = repr(analysis)
    report = service.build_report(analysis)

    assert repr(analysis) == before
    assert report["read_only"] is True
    assert report["automatic_changes"] is False
