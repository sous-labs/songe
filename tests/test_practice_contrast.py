"""Contrasts cover tasks that a short-answer lesson must leave alone."""
import asyncio

from songe.practice import store as practice

SIGNAL = {'id': 'a' * 64, 'lesson': 'Say when a requested detail is absent.', 'text': 'say when it is absent'}
KINDS = ('code', 'explanation', 'creative', 'planning')


class Writer:
    def __init__(self):
        self.prompts = []

    async def ask(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        kind = next((k for k in KINDS if f'Task family: {k}\n' in prompt), 'everyday')
        return {'messages': [f'A complete {kind} request {n}' for n in range(2)]}


def test_eight_contrasts_cover_four_task_families_without_repeating_requests():
    writer = Writer()
    texts = asyncio.run(practice.contrast_messages(writer, SIGNAL, 8))
    assert len(texts) == len(set(texts)) == 8
    assert len(writer.prompts) == 4
    assert all(sum(f'Task family: {kind}\n' in p for p in writer.prompts) == 1 for kind in KINDS)
    assert 'code and an explanation' in writer.prompts[0]
    assert 'short poem' in writer.prompts[2]


def test_old_contrasts_get_one_bounded_refresh_with_new_ids(store, monkeypatch):
    monkeypatch.setattr(practice, 'lesson_signals', lambda s: [SIGNAL])
    practice.save(store, {'id': SIGNAL['id'] + '#v1', 'signal_id': SIGNAL['id'], 'drop': None})
    old = {'id': SIGNAL['id'] + '#c8', 'signal_id': SIGNAL['id'], 'drop': None,
           'variant': 8, 'contrast': True, 'messages': [{'role': 'user', 'content': 'an old everyday task'}]}
    practice.save(store, old)
    practice.retire_legacy_contrast(store)
    saved = next(r for r in practice.practice(store) if r.get('contrast'))
    assert saved['id'] == old['id'] and saved['messages'] == old['messages']
    assert saved['drop'] == 'legacy_contrast_coverage'
    assert practice.wanted_contrast(store, 8) == [(SIGNAL, list(range(9, 17)))]
    for number in range(9, 17):
        practice.save(store, old | {'id': SIGNAL['id'] + f'#c{number}', 'variant': number,
                                   'contrast_revision': practice.CONTRAST_REVISION, 'drop': 'changes'})
    # Failed attempts still spend the allowance; restarting never refunds them.
    practice.retire_legacy_contrast(store)
    assert practice.wanted_contrast(store, 8) == []


def test_a_lesson_cluster_shares_its_refresh_allowance(store, monkeypatch):
    sibling = SIGNAL | {"id": "b" * 64}
    monkeypatch.setattr(practice, "lesson_signals", lambda s: [SIGNAL, sibling])
    monkeypatch.setattr(practice, "clusters", lambda *a: [[SIGNAL, sibling]])
    for signal in (SIGNAL, sibling):
        practice.save(store, {"id": signal["id"] + "#v1", "signal_id": signal["id"], "drop": None})
        for number in range(1, 5):
            practice.save(store, {"id": signal["id"] + f"#c{number}", "signal_id": signal["id"],
                                  "drop": None, "variant": number, "contrast": True,
                                  "contrast_revision": practice.CONTRAST_REVISION})
    assert practice.wanted_contrast(store, 8) == []


def test_each_family_batch_has_one_task_kind_instead_of_mixed_everyday_tasks():
    writer = Writer()
    asyncio.run(practice.contrast_messages(writer, SIGNAL, 8))
    for prompt in writer.prompts:
        assert "EVERY message must belong to this family" in prompt
        assert "everyday questions and tasks of other kinds" not in prompt
        assert "include needed code, inputs and facts" in prompt


def test_an_unfilled_code_placeholder_is_not_a_contrast_request():
    class MissingCode(Writer):
        async def ask(self, prompt, *args, **kwargs):
            answer = await super().ask(prompt, *args, **kwargs)
            if 'Task family: code\n' in prompt:
                answer['messages'][0] = 'Why does this crash? Here is the snippet: [code].'
            return answer

    texts = asyncio.run(practice.contrast_messages(MissingCode(), SIGNAL, 8))
    assert len(texts) == 7
    assert all('[code]' not in text for text in texts)
