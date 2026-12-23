"""Deterministic issue coverage scoring for inference."""

LINEAR_SCORE_PROFILE = "linear"
UNWEIGHTED_SCORE_PROFILE = "unweighted"
SEVERITY_SCORE_PROFILE = "default"
SEVERITY_WEIGHTS = {"minor": 1, "moderate": 2, "severe": 4}


def severity_burden(evaluation, available_shot_ids):
    """Validate the complete ledger and return integer (burden, shot count)."""
    from cineevolve.protocol.severity import parse_severity
    available_shot_ids = tuple(available_shot_ids)
    text = evaluation if isinstance(evaluation, str) else evaluation.canonical_text
    parsed = parse_severity(text, tuple(available_shot_ids))
    linear_issue_score(parsed.original, available_shot_ids)  # Validate actual N and scope.
    return sum(SEVERITY_WEIGHTS[x] for x in parsed.severities.values()), len(available_shot_ids)


def severity_issue_score(evaluation, available_shot_ids):
    burden, count = severity_burden(evaluation, available_shot_ids)
    return 5.0 - burden / count


def parse_scored_evaluation(text, available_shot_ids, score_profile=SEVERITY_SCORE_PROFILE):
    """Score the final Severity ledger or an explicitly selected Issues-only profile."""
    from dataclasses import replace
    from cineevolve.errors import ProtocolError
    from cineevolve.protocol.parser import parse_evaluation_response
    available_shot_ids = tuple(available_shot_ids)
    if score_profile == SEVERITY_SCORE_PROFILE:
        from cineevolve.protocol.severity import parse_severity
        try:
            parsed = parse_severity(text, tuple(available_shot_ids))
            score = severity_issue_score(parsed, available_shot_ids)
        except (TypeError, ValueError) as exc:
            raise ProtocolError(str(exc)) from exc
        return replace(parsed.original,
                       think=replace(parsed.original.think, body=parsed.canonical_text[len('<think>\n'):-len('\n</think>')]),
                       canonical_text=parsed.canonical_text, score=score, score_literal=str(score))
    if score_profile not in (LINEAR_SCORE_PROFILE, UNWEIGHTED_SCORE_PROFILE):
        raise ValueError("unknown evaluation score profile")
    parsed = parse_evaluation_response(text, available_shot_ids=available_shot_ids)
    if score_profile == UNWEIGHTED_SCORE_PROFILE:
        return parsed
    score = linear_issue_score(parsed, available_shot_ids)
    return replace(parsed, score=score, score_literal=str(score))


def linear_issue_score(evaluation, available_shot_ids):
    """Count each affected shot once, regardless of issue count or type."""
    shots = tuple(available_shot_ids)
    problems = {shot for issue in evaluation.think.issues for shot in issue.scope}
    if not 3 <= len(shots) <= 6 or len(set(shots)) != len(shots) or not problems <= set(shots):
        raise ValueError("score requires one actual legal 3-6-shot storyboard")
    # No rounding before strict improvement, or stopping checks.
    return 5.0 - 4.0 * len(problems) / len(shots)
