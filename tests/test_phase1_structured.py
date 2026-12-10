"""Synthetic SQLite regressions for structured updates and the tool boundary."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import threading
from typing import Any
import unittest
from unittest.mock import patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.embedder import HashEmbedder
from astakos_memory.store import AstakosStore


class StructuredUpdateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.path = self.home / 'facts.db'
        self.store = AstakosStore(self.path, HashEmbedder(), profile_id='synthetic')
        self.addCleanup(self.store.close)
        self.owner = AccessContext(profile_id='synthetic', user_id='owner', session_id='one', verified_channel='desktop')

    def seed(self, value, **kw):
        return self.store.add_fact('Το δοκιμαστικό ραντεβού είναι προγραμματισμένο.',
                                   ctx=self.owner, structured_value=value, **kw)

    def test_patch_preserves_nested_fields_and_previous_revision(self):
        before = {'appointment_time': '10:00', 'location': 'Thessaloniki',
                  'extra': {'day': '2031-02-13', 'seen_at': '2031-02-12T11:00:00+02:00',
                            'barcode': ['a', 'b'], 'confirmed': True, 'people': 2}}
        old = self.seed(before)
        base = self.store.list_active(ctx=self.owner)[0]
        new = self.store.update_fact(base['content'], ctx=self.owner, replaces_id=old['id'],
              expected_revision=1, structured_value={'appointment_time': '11:30', 'extra': {'people': 3}})
        self.assertEqual('updated', new['status'])
        self.assertEqual(2, new['revision'])
        history = {row['id']: row for row in self.store.history(ctx=self.owner)}
        self.assertEqual(before, history[old['id']]['structured_value'])
        self.assertEqual(new['id'], history[old['id']]['superseded_by'])
        self.assertEqual({**before, 'appointment_time': '11:30', 'extra': {**before['extra'], 'people': 3}},
                         history[new['id']]['structured_value'])

    def test_object_order_numbers_booleans_array_order_and_noop(self):
        old = self.seed({'n': 1, 'a': [1, False], 'o': {'x': 2, 'y': True}})
        base = self.store.list_active(ctx=self.owner)[0]
        def update(target, value):
            return self.store.update_fact(base['content'], ctx=self.owner, replaces_id=target, structured_value=value)
        self.assertEqual('unchanged', update(old['id'], {'o': {'y': True, 'x': 2.0}, 'n': 1.0})['status'])
        flip = update(old['id'], {'n': True, 'a': [False, 1]})
        self.assertEqual('updated', flip['status'])
        self.assertIs(self.store.list_active(ctx=self.owner)[0]['structured_value']['n'], True)
        self.assertEqual('unchanged', update(flip['id'], {'a': [False, 1]})['status'])
        self.assertEqual(2, len(self.store.history(ctx=self.owner)))

    def test_invalid_json_and_target_do_not_write(self):
        old = self.seed({'n': 1})
        base = self.store.list_active(ctx=self.owner)[0]
        invalid: tuple[Any, ...] = (['not an object'], {'x': float('nan')}, {'x': {12: True}}, {'x': (1, 2)})
        for value in invalid:
            result = self.store.update_fact(base['content'], ctx=self.owner, replaces_id=old['id'], structured_value=value)
            self.assertEqual('invalid_structured_value', result['reason'])
        result = self.store.update_fact(base['content'], ctx=self.owner, replaces_id=' ', slot_key='test')
        self.assertEqual('invalid_replaces_id', result['reason'])
        self.assertEqual([old['id']], [f['id'] for f in self.store.history(ctx=self.owner)])

    def test_channel_boundary_applies_before_explicit_update(self):
        old = self.seed({'n': 1}, applicable_channel='desktop')
        other = AccessContext(profile_id='synthetic', user_id='owner', session_id='one', verified_channel='telegram')
        unknown = self.store.update_fact('Νέα τιμή.', ctx=other, replaces_id='does-not-exist')
        denied = self.store.update_fact('Νέα τιμή.', ctx=other, replaces_id=old['id'])
        self.assertEqual(unknown, denied)
        self.assertEqual('rejected', denied['status'])
        self.assertEqual(old['id'], self.store.list_active(ctx=self.owner)[0]['id'])

    def test_add_same_text_with_other_structured_value_is_not_a_duplicate(self):
        original = self.seed({'n': 1}, slot_key='test.number')
        self.assertEqual('added', original['status'])
        other = self.seed({'n': 2}, slot_key='test.number')
        self.assertEqual('conflict_active_slot', other['status'])

    def test_unknown_exact_slot_does_not_return_unrelated_history(self):
        self.seed({'n': 1}, slot_key='test.number')
        self.assertEqual([], self.store.history(ctx=self.owner, slot_key='unknown.slot'))

    def test_patch_preserves_shared_owner_and_omitted_relationships(self):
        old = self.store.add_fact('Nimbus Observatory records cloud types.', entity='Nimbus Observatory',
            state_markers=['registered'], structured_value={'n': 1},
            relationships=[{'predicate': 'archives_at', 'object': 'Synthetic Archive'}])
        result = self.store.update_fact('Nimbus Observatory records cloud types.', ctx=self.owner,
                                       replaces_id=old['id'], structured_value={'n': 2})
        other = AccessContext(profile_id='synthetic', user_id='another-reader')
        current, = self.store.list_active(ctx=other)
        self.assertEqual(result['id'], current['id'])
        self.assertEqual('', current['owner_user_id'])
        self.assertEqual(['registered'], current['state_markers'])
        rows = self.store._conn.execute("SELECT source_fact_id FROM entity_relationships WHERE status='active'").fetchall()
        self.assertEqual([current['id']], [r[0] for r in rows])

    def test_tool_slot_only_write_cannot_ignore_second_channel(self):
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider.initialize('one', hermes_home=str(self.home), user_id='owner', platform='desktop', embedder=HashEmbedder())
        for ch, score in [('desktop', 10), ('telegram', 20)]:
            provider._store.add_fact(f'Juniper threshold is {score}.', ctx=provider._turn_ctx(),
                slot_key='juniper.threshold', applicable_channel=ch)
        result = json.loads(provider.handle_tool_call('astakos_remember',
            {'slot_key':'juniper.threshold', 'content':'Juniper threshold is 11.'}))
        self.assertEqual('ambiguous_slot_target', result['reason'])

    def test_explicit_whole_object_replacement_can_clear_data(self):
        old = self.seed({'n': 1, 'days': ['2031-02-13']})
        base = self.store.list_active(ctx=self.owner)[0]
        changed = self.store.update_fact(base['content'], ctx=self.owner, replaces_id=old['id'],
                                         structured_value={}, replace_structured_value=True)
        self.assertEqual('updated', changed['status'])
        self.assertEqual({}, self.store.list_active(ctx=self.owner)[0]['structured_value'])
        replay = self.store.update_fact(base['content'], ctx=self.owner, replaces_id=changed['id'],
                                        structured_value={}, replace_structured_value=True)
        self.assertEqual('unchanged', replay['status'])

    def test_session_and_owner_are_part_of_the_mutation_scope(self):
        old = self.seed({'n': 1}, visibility='session')
        for user, session in [('owner', 'other-session'), ('other-owner', 'one')]:
            denied = self.store.update_fact('Νέα τιμή.', replaces_id=old['id'],
                ctx=AccessContext(profile_id='synthetic', user_id=user, session_id=session))
            self.assertEqual('target_not_found_or_unauthorized', denied['reason'])
        self.assertEqual(old['id'], self.store.list_active(ctx=self.owner)[0]['id'])

    def test_two_store_instances_apply_partial_patch_at_most_once(self):
        old = self.seed({'n': 1})
        base = self.store.list_active(ctx=self.owner)[0]
        second = AstakosStore(self.path, HashEmbedder(), profile_id='synthetic')
        self.addCleanup(second.close)
        start = threading.Barrier(2)
        results = []
        def writer(store, n):
            start.wait(timeout=5)
            results.append(store.update_fact(base['content'], ctx=self.owner, replaces_id=old['id'],
                           expected_revision=1, structured_value={'n': n})['status'])
        threads = [threading.Thread(target=writer, args=(store, n)) for store, n in [(self.store, 2), (second, 3)]]
        for th in threads: th.start()
        for th in threads: th.join(10)
        self.assertEqual(['rejected', 'updated'], sorted(results))
        self.assertEqual(2, len(self.store.history(ctx=self.owner)))

    def test_remember_tool_accepts_patch_and_preserves_target_visibility(self):
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        with patch('astakos_memory.FastEmbedMultilingualEmbedder', return_value=HashEmbedder()):
            provider.initialize('one', hermes_home=str(self.home), user_id='owner', platform='desktop')
        content = 'Το δοκιμαστικό project έχει δύο μετρήσεις.'
        def remember(**args):
            return json.loads(provider.handle_tool_call('astakos_remember', dict(content=content, **args)))
        old = remember(slot_key='synthetic.rating', visibility='user_private', structured_value={'one': 1, 'two': 'old'})
        self.assertEqual('rejected', remember(replaces_id='', slot_key='other')['status'])
        stale = remember(replaces_id=old['id'], expected_revision=9, structured_value={'two': 'new'})
        self.assertEqual('stale_revision', stale['reason'])
        current = remember(replaces_id=old['id'], expected_revision=1, structured_value={'two': 'new'})
        self.assertEqual('updated', current['status'])
        results = json.loads(provider.handle_tool_call('astakos_history', {'slot_key': 'synthetic.rating'}))['history']
        self.assertEqual({'one': 1, 'two': 'new'}, next(r for r in results if r['id'] == current['id'])['structured_value'])
        self.assertEqual('user_private', provider._store.list_active(ctx=provider._turn_ctx())[0]['visibility'])
