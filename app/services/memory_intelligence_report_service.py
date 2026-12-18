"""Structured, explainable reports for NOVARA_AI memory intelligence.

This module is strictly read-only. It analyzes existing intelligence results
and creates findings and recommendations without changing stored memories.
"""

from __future__ import annotations

from typing import Any


class MemoryIntelligenceReportService:
    """Convert memory intelligence comparisons into actionable audit findings."""

    CONFIDENCE_HIGH = 0.90
    CONFIDENCE_MEDIUM = 0.70

    RELATION_ALIASES = {
        "exact_duplicate": "exact_duplicate",
        "duplicate": "exact_duplicate",
        "semantic_duplicate": "semantic_duplicate",
        "near_duplicate": "semantic_duplicate",
        "conflict": "conflict",
        "contradiction": "conflict",
        "related": "related_distinct",
        "related_distinct": "related_distinct",
    }

    PRIORITY = {
        "conflict": 1,
        "exact_duplicate": 2,
        "semantic_duplicate": 3,
        "related_distinct": 4,
    }

    def _confidence_level(self, confidence: float) -> str:
        if confidence >= self.CONFIDENCE_HIGH:
            return "high"
        if confidence >= self.CONFIDENCE_MEDIUM:
            return "medium"
        return "low"

    def _explain_finding(
        self,
        relation: str,
        confidence: float,
        comparison: dict[str, Any],
    ) -> str:
        explanation = comparison.get("explanation") or comparison.get("reason")

        if explanation:
            return str(explanation).strip()

        if relation == "exact_duplicate":
            return (
                "Both memories contain the same normalized information. "
                "Keeping both may create redundant retrieval results."
            )

        if relation == "semantic_duplicate":
            if confidence >= self.CONFIDENCE_HIGH:
                return (
                    "The memories appear to express the same underlying fact "
                    "despite differences in wording."
                )
            return (
                "The memories appear similar in meaning, but the match is not "
                "strong enough to assume they are interchangeable."
            )

        if relation == "conflict":
            return (
                "The memories appear to assign different values to the same "
                "fact or subject. This may indicate an outdated value, a "
                "correction, or a genuine inconsistency."
            )

        return (
            "The memories share context or subject matter, but available "
            "evidence does not establish that they are duplicates."
        )

    def _context_review_required(
        self,
        comparison: dict[str, Any],
    ) -> bool:
        """Detect explicit signals that a comparison needs contextual review.

        These flags must come from the upstream comparison data. The report
        layer does not guess dates, scopes, or subject identity from wording.
        """
        review_flags = (
            "temporal_update",
            "is_temporal_update",
            "different_context",
            "context_mismatch",
            "different_scope",
            "scope_mismatch",
            "superseded",
            "is_superseded",
            "uncertain_context",
            "context_ambiguous",
        )

        if any(comparison.get(flag) is True for flag in review_flags):
            return True

        same_context = comparison.get("same_context")
        same_scope = comparison.get("same_scope")

        if same_context is False or same_scope is False:
            return True

        return False

    def _conservative_proposal(
        self,
        relation: str,
        confidence: float,
        comparison: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Require explicit contextual review for ambiguous findings."""
        if self._context_review_required(comparison):
            return {
                "action": "review_context",
                "description": (
                    "Check whether these memories refer to different times, "
                    "contexts, scopes, or updated information before treating "
                    "them as duplicates or contradictions."
                ),
                "requires_user_approval": True,
            }

        if relation == "conflict" and confidence < 0.90:
            return {
                "action": "manual_review",
                "description": (
                    "The conflict confidence is below the correction threshold. "
                    "Verify the subject, context, and recency of both memories "
                    "before proposing a correction."
                ),
                "requires_user_approval": True,
            }

        return self._proposal(relation, confidence)

    def _proposal(
        self,
        relation: str,
        confidence: float,
    ) -> dict[str, Any] | None:
        if relation == "exact_duplicate":
            return {
                "action": "review_for_consolidation",
                "description": (
                    "Review these records for possible consolidation while "
                    "preserving their original content and audit history."
                ),
                "requires_user_approval": True,
            }

        if relation == "semantic_duplicate":
            if confidence >= self.CONFIDENCE_HIGH:
                return {
                    "action": "review_for_consolidation",
                    "description": (
                        "Compare both memories and propose a single canonical "
                        "version. Do not consolidate automatically."
                    ),
                    "requires_user_approval": True,
                }

            return {
                "action": "manual_review",
                "description": (
                    "Review whether these memories express the same fact "
                    "before considering consolidation."
                ),
                "requires_user_approval": True,
            }

        if relation == "conflict":
            return {
                "action": "review_for_correction",
                "description": (
                    "Determine whether one memory supersedes the other. "
                    "If appropriate, propose an explicit correction that "
                    "preserves the change history."
                ),
                "requires_user_approval": True,
            }

        return None

    def _normalize_comparison(
        self,
        comparison: dict[str, Any],
        index: int,
    ) -> dict[str, Any] | None:
        raw_relation = (
            comparison.get("relation")
            or comparison.get("type")
            or comparison.get("classification")
            or comparison.get("relationship")
        )

        if not raw_relation:
            return None

        relation = self.RELATION_ALIASES.get(
            str(raw_relation).strip().lower()
        )

        if relation is None:
            return None

        try:
            confidence = float(comparison.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0

        confidence = max(0.0, min(1.0, confidence))

        memory_a = (
            comparison.get("memory_a")
            or comparison.get("memory1")
            or comparison.get("first_memory")
            or comparison.get("memory_1")
        )

        memory_b = (
            comparison.get("memory_b")
            or comparison.get("memory2")
            or comparison.get("second_memory")
            or comparison.get("memory_2")
        )

        finding_id = comparison.get("id") or f"finding-{index + 1}"

        explanation = self._explain_finding(
            relation,
            confidence,
            comparison,
        )

        if self._context_review_required(comparison):
            explanation += (
                " Explicit context or temporal ambiguity was detected; "
                "this finding should not be treated as a confirmed "
                "contradiction or duplicate."
            )

        finding = {
            "finding_id": str(finding_id),
            "category": relation,
            "confidence": confidence,
            "confidence_level": self._confidence_level(confidence),
            "explanation": explanation,
            "memory_a": memory_a,
            "memory_b": memory_b,
            "priority": self.PRIORITY[relation],
            "proposal": self._conservative_proposal(relation, confidence, comparison),
            "source": "memory_intelligence_analysis",
        }

        return finding

    def build_report(
        self,
        analysis: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a prioritized structured report from existing analysis."""

        comparisons = analysis.get("comparisons", [])

        if not isinstance(comparisons, list):
            comparisons = []

        findings = []

        for index, comparison in enumerate(comparisons):
            if not isinstance(comparison, dict):
                continue

            finding = self._normalize_comparison(comparison, index)

            if finding is not None:
                findings.append(finding)

        findings.sort(
            key=lambda item: (
                item["priority"],
                -item["confidence"],
            )
        )

        counts = {
            "exact_duplicates": 0,
            "semantic_duplicates": 0,
            "conflicts": 0,
            "related_distinct": 0,
            "high_confidence": 0,
            "medium_confidence": 0,
            "low_confidence": 0,
            "actionable_proposals": 0,
        }

        for finding in findings:
            category = finding["category"]

            if category == "exact_duplicate":
                counts["exact_duplicates"] += 1
            elif category == "semantic_duplicate":
                counts["semantic_duplicates"] += 1
            elif category == "conflict":
                counts["conflicts"] += 1
            elif category == "related_distinct":
                counts["related_distinct"] += 1

            confidence_level = finding["confidence_level"]
            counts[f"{confidence_level}_confidence"] += 1

            if finding["proposal"] is not None:
                counts["actionable_proposals"] += 1

        return {
            "status": analysis.get("status", "completed"),
            "report_type": "memory_intelligence_audit",
            "read_only": True,
            "automatic_changes": False,
            "summary": counts,
            "findings": findings,
            "recommendations": [
                finding
                for finding in findings
                if finding["proposal"] is not None
            ],
            "message": self.format_report(counts, findings),
        }

    def format_report(
        self,
        counts: dict[str, int],
        findings: list[dict[str, Any]],
    ) -> str:
        """Render a readable summary suitable for NOVARA_AI chat."""

        lines = [
            "NOVARA_AI Memory Intelligence Audit",
            "",
            f"Exact duplicates: {counts['exact_duplicates']}",
            f"Semantic duplicates: {counts['semantic_duplicates']}",
            f"Conflicts: {counts['conflicts']}",
            f"Related but distinct: {counts['related_distinct']}",
            f"Actionable proposals: {counts['actionable_proposals']}",
            "",
        ]

        if not findings:
            lines.append(
                "No duplicate, conflict, or related-memory findings "
                "were returned by the analysis."
            )
        else:
            lines.append("Prioritized findings:")

            for index, finding in enumerate(findings[:25], start=1):
                category = finding["category"].replace("_", " ").title()
                confidence = finding["confidence"]
                level = finding["confidence_level"].upper()

                lines.append(
                    f"{index}. {category} "
                    f"(confidence: {confidence:.0%}, {level})"
                )
                lines.append(f"   Explanation: {finding['explanation']}")

                proposal = finding["proposal"]

                if proposal:
                    lines.append(
                        f"   Suggested action: {proposal['description']}"
                    )

        lines.extend(
            [
                "",
                "Safety: This report is read-only. No memories were "
                "deleted, consolidated, or modified.",
                "Recommendations require review and explicit approval.",
            ]
        )

        return "\n".join(lines)


memory_intelligence_report_service = MemoryIntelligenceReportService()
