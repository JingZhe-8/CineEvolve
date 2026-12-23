"""Severity prompt transformations for storyboard inference."""
from .severity import RUBRIC, REVISION_NOTE


def critic_system(old):
    marker = 'After the complete private audit and final counterevidence check, output'
    if old.count(marker) != 1:
        raise ValueError('Unknown original critic format block')
    prefix = old.split(marker)[0].replace('categories, severities, causes', 'categories, causes')
    return prefix + 'After the complete private audit and final counterevidence check, output one English <think> block.\n\n' + RUBRIC + '''\n
The complete output is exactly:
<think>
Issues:
- shot_XX: one self-contained sentence of confirmed problems owned by this target
Severity:
- shot_XX: minor|moderate|severe
</think>
Repeat the target lines as needed in fixed shot order. For no retained issues,
use '- none' in BOTH sections. The shown alternatives are schema placeholders,
not literal values to copy. Emit no other block, score, commentary, or postscript.
'''


def revision_system(old):
    needle = 'complete `current_evaluation_think` in the `Issues:` ledger format'
    if old.count(needle) != 1:
        raise ValueError('Unknown revision input contract')
    return old.replace(needle, 'complete `current_evaluation_think` containing `Issues:` and `Severity:` ledgers') + '\n' + REVISION_NOTE + '\n'


def system_for_score(prompts, role, score_profile):
    from cineevolve.prompts import runtime_prompt
    from cineevolve.scoring import SEVERITY_SCORE_PROFILE
    original = runtime_prompt(prompts, role)
    if score_profile != SEVERITY_SCORE_PROFILE:
        return original
    if prompts.version != 'final':
        raise ValueError('Severity scoring requires the final prompt inventory')
    return critic_system(original) if role == 'evaluation' else revision_system(original) if role == 'revision' else original
