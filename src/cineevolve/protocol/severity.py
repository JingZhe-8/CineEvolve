"""Shot severity contract used by the critic and revision policy."""
from __future__ import annotations

import re
from dataclasses import dataclass

from cineevolve.protocol.parser import parse_evaluation_response

LEVELS = ('minor', 'moderate', 'severe')
RUBRIC = '''SHOT-LEVEL SEVERITY
After completing the existing evidence-based Issues ledger, assign exactly one
overall severity to each problematic shot. Assess only the retained issues.
Severity is not an invitation to find, rewrite, split or add complaints. Allowed
visual variation or an optional stylistic preference is not a defect. Apply the
existing visual evidence and issue-admission rules BEFORE assigning severity.
For accepted issues, use the following shared impact standard:

Assign impact, not compliance with the wording of a shot plan.
Read the supplied complaint literally. Distinguish what it says is WRONG from
what a viewer can still correctly understand. Do not imagine additional defects.

SEVERE: an explicit principal identity replacement, duplication, confusion or
loss; a grossly incoherent principal body/physical interaction; or loss/reversal
of an essential story fact. An essential story fact answers who acts on whom,
what important event actually happens, what causal object makes it possible,
or what decisive result is revealed. Merely recognizing the setting or a generic
conversation cannot compensate for that failure. Conversely, not every planned
gesture, phase of movement or framing choice is an essential story fact.
Missing/incorrect intermediate movement is not automatically severe. Different
hair/clothes alone does not prove a different person. Require the original
complaint to establish the stronger failure, not your speculation.

MODERATE: no severe failure, but meaningful action/interaction realization is
inaccurate, or a substantial stable visual fact is inconsistent. This covers
changed principal hairstyle/large costume block, salient recurring object or
place, and explicitly established participant arrangement/direction. The event
is still recognizable, but its execution or continuity is impaired. A real
cross-shot position exchange is different from a mere camera preference.

MINOR: only a local presentation/detail discrepancy. Camera distance/viewpoint,
screen composition, hand choice, head/gaze direction or a small pose variation
is minor when the same event remains depicted and no substantial established
continuity fact changes. Small removable accessories, clothing trim/fastenings,
surface details and incidental background construction/mounting are minor unless
the original story makes that particular detail causally important. A local
detail does not become a large continuity break merely because the complaint
compares it with another shot or calls it conspicuous/required/contradictory.

Boundary checks before answering:
- Separate actual principal identity from wardrobe/hair; separate a whole
  garment/large appearance block from an accessory or small garment detail.
- Separate a different/absent event from an imperfect phase of the same event,
  and separate that phase from a small pose/head/hand variation.
- Separate an established spatial relationship from an isolated framing choice.
- Separate an essential causal object/result from its incidental decoration,
  covering, mounting or position. A missing causal object cannot be excused by
  the survival of generic conversation; an incidental change is not causal loss.
Do not turn a reported partial defect into a stronger unreported conclusion.
Several complaints get the highest independently supported impact, not a sum;
the number of complaints or their wording never automatically escalates a shot.

OUTPUT EXTENSION
Keep the existing Issues ledger unchanged in structure. Inside the same <think>
block, append a Severity: section. Use one line '- shot_XX: minor|moderate|severe'
per problematic shot, ordered by shot ID. Its keys must equal the union of the
Issues scopes. For Issues: followed by '- none', use Severity: followed by '- none'.
Do not output scores, explanations in the Severity section, extra grades, or an
unknown/none grade for a problematic shot.'''

REVISION_NOTE = '''SEVERITY FEEDBACK
The current critique includes an Issues ledger and a Severity ledger. Each
problematic shot has one overall level: minor (limited local impact), moderate
(conspicuous impairment but the main event remains understandable), or severe
(principal contribution fails or gross principal-subject deformation).
Use these levels to understand the reported impact. They do not override visual
evidence, enlarge the allowed repair scope, require changing shot count, or
change the existing director output/tool protocol.'''


@dataclass(frozen=True)
class SeverityEvaluation:
    original: object
    severities: dict[str, str]
    canonical_text: str


def issue_shots(original_text: str, available_shot_ids: tuple[str, ...]):
    parsed = parse_evaluation_response(original_text, available_shot_ids=available_shot_ids)
    ids = sorted({s for i in parsed.think.issues for s in i.scope})
    return parsed, ids


def append_severity(original_text, severities, available_shot_ids):
    parsed, ids = issue_shots(original_text, available_shot_ids)
    if set(severities) != set(ids) or any(v not in LEVELS for v in severities.values()):
        raise ValueError('severity must cover exactly the original issue shots with legal levels')
    if not original_text.endswith('\n</think>'):
        raise ValueError('original target is not canonical')
    lines = [f'- {s}: {severities[s]}' for s in ids] or ['- none']
    return original_text[:-len('\n</think>')] + '\nSeverity:\n' + '\n'.join(lines) + '\n</think>'


def parse_severity(text, available_shot_ids):
    if not text.startswith('<think>\n') or not text.endswith('\n</think>') or text.count('\nSeverity:\n') != 1:
        raise ValueError('one canonical Think block and one Severity ledger required')
    old, tail = text.split('\nSeverity:\n')
    old += '\n</think>'
    parsed, ids = issue_shots(old, available_shot_ids)
    lines = tail[:-len('\n</think>')].splitlines()
    if not ids:
        if lines != ['- none']:
            raise ValueError('no issues requires empty severity ledger')
        grades = {}
    else:
        grades = {}
        for line in lines:
            m = re.fullmatch(r'- (shot_\d{2}): (minor|moderate|severe)', line)
            if not m or m[1] in grades:
                raise ValueError('invalid or duplicate severity line')
            grades[m[1]] = m[2]
        if list(grades) != ids:
            raise ValueError('severity shot IDs must exactly match sorted issue scopes')
    return SeverityEvaluation(parsed, grades, append_severity(old, grades, available_shot_ids))
