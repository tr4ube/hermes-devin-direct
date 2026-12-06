import os
import pathlib
import sys
import tempfile
import time
from unittest.mock import patch

R = pathlib.Path('/home/tr4ube/src/hermes-devin-direct-wt-build')
sys.path.insert(0, str(R / 'hermes_plugin/devin-direct'))
import session
from client import DevinDirectClient


def msg(t):
    return {'role': 'user', 'content': t}


tools = [{'type': 'function', 'function': {'name': 'terminal', 'parameters': {'type': 'object'}}}]

with tempfile.TemporaryDirectory() as d:
    os.environ['HERMES_HOME'] = d
    exe = pathlib.Path(d) / 'devin'
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{R}/tests/fake_devin_direct.py" "$@"\n')
    exe.chmod(0o700)
    c = DevinDirectClient(command=str(exe), idle_timeout=.35, env={'HOME': d, 'PATH': '/usr/bin:/bin'})

    def run(hist, **kw):
        return c.create(model='swe-2-1-medium', messages=hist, tools=tools, **kw)

    try:
        # 1a: ID-less requests (auxiliary) should not linger or reuse sessions
        start = [msg('にゃっほ〜 STREAM_CHUNKS')]
        a = run(start)
        active_after_a = len(c.active_sessions())
        sa_pid = c.active_sessions()[0].pid if c.active_sessions() else None
        b = run(start)
        sb_pid = c.active_sessions()[-1].pid if c.active_sessions() else None
        follow = run(start + [{'role': 'assistant', 'content': a.choices[0].message.content}, msg('A followup')])
        print(
            'idless requests: same_first_reply',
            a.choices[0].message.content == b.choices[0].message.content,
            'active_after_a', active_after_a,
            'active_after_follow', len(c.active_sessions()),
            'A pid', sa_pid,
            'B pid', sb_pid,
            'followup', follow.choices[0].message.content.split()[:2],
        )

        # 1b: Parked A must NOT be terminated when B starts with identical system + first message
        parked = [msg('CALL_TOOL:terminal:{"command":"date"}')]
        run(parked, hermes_session_id='A')
        sa = next(s for s in c.active_sessions() if s.hermes_session_id == 'A')
        pa = sa.process
        call_a = next(iter(sa.mcp_server._in_flight))
        run(parked, hermes_session_id='B')
        print('B first call: A terminated', pa.poll() is not None, 'A alive', sa.alive())

        # 2: cancel after tool_calls must immediately release parked HTTP handler and kill process tree
        sb = next(s for s in c.active_sessions() if s.hermes_session_id == 'B')
        call_b = next(iter(sb.mcp_server._in_flight))
        c.cancel()
        print(
            'cancel after tool_calls: A alive', sa.alive(),
            'A handler waiting', not call_a.done_event.is_set(),
            'B alive', sb.alive(),
            'B handler waiting', not call_b.done_event.is_set(),
        )

        # Idle reap check for a parked named session
        run(parked, hermes_session_id='idle_test')
        si = next(s for s in c.active_sessions() if s.hermes_session_id == 'idle_test')
        pi = si.process
        call_i = next(iter(si.mcp_server._in_flight))
        time.sleep(.9)
        print('parked idle: exited', pi.poll() is not None, 'handler released', call_i.done_event.is_set())

        # Denied tool result keeps session; steer and model change replace it
        for change in ['denied', 'steer', 'model']:
            first = run(parked, hermes_session_id='steer')
            old = next(s for s in c.active_sessions() if s.hermes_session_id == 'steer')
            answer = first.choices[0].message
            hist = parked + [
                {'role': 'assistant', 'content': answer.content, 'tool_calls': [x.model_dump() for x in answer.tool_calls]},
                {'role': 'tool', 'tool_call_id': answer.tool_calls[0].id, 'content': 'permission denied', 'is_error': True},
            ]
            if change == 'steer':
                hist.append(msg('steer'))
            if change == 'model':
                c.create(model='swe-2-1-low', messages=hist, tools=tools, hermes_session_id='steer')
            else:
                run(hist, hermes_session_id='steer')
            print(change, 'original process alive', old.alive())
    finally:
        c.close()

    # 3: env helper failure must refuse to start instead of falling back to os.environ
    with patch.dict(os.environ, {'GH_TOKEN': 'dummy'}):
        from agent import acp_client
        print('normal child env has dummy GH_TOKEN:', 'GH_TOKEN' in session._sanitized_base_env())
        with patch.object(acp_client, '_build_subprocess_env', side_effect=RuntimeError('boom')):
            try:
                env_out = session._sanitized_base_env()
                print('env helper failure retains dummy GH_TOKEN:', 'GH_TOKEN' in env_out)
            except Exception as exc:  # noqa: BLE001
                print('env helper failure raised:', type(exc).__name__, getattr(exc, 'status_code', None), str(exc))
