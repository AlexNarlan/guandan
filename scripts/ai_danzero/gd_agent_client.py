#!/usr/bin/env python3
"""通用对外智能体客户端（gd-agent-v1）：通过 stdin/stdout JSONL 驱动外部/我方智能体进程。

协议与任何棋牌平台无关；对局平台只需：
1. 启动一个实现了 gd-agent-v1 的进程（例如 `node out/externalAgent.mjs --agent hard`）；
2. 每局前调用 reset()；
3. 每个决策构造 canonical state 调用 decide(state)，拿到 'pass' 或 {'cards':[...], 'type':...}。
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class GdAgentClient:
    protocol = 'gd-agent-v1'

    def __init__(self, command: list[str], cwd: str | Path | None = None):
        self.command = list(command)
        self.cwd = str(cwd) if cwd is not None else None
        self.proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=self.cwd,
        )
        hello = self._request({'cmd': 'hello'})
        if hello.get('protocol') != self.protocol:
            raise RuntimeError(f'外部智能体协议不匹配: {hello!r}')
        self.info = hello

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ''
            raise RuntimeError(f'外部智能体进程退出: {err[-2000:]}')
        resp = json.loads(line)
        if not resp.get('ok', False):
            raise RuntimeError(f"外部智能体错误: {resp.get('error', resp)}")
        return resp

    def reset(self) -> None:
        self._request({'cmd': 'reset'})

    def decide(self, state: dict[str, Any]) -> Any:
        resp = self._request({'cmd': 'decide', 'state': state})
        return resp['action']

    def tribute(self, hand: list[str], level: str, options: list[str]) -> str:
        resp = self._request(
            {'cmd': 'tribute', 'request': {'hand': hand, 'level': level, 'options': options}}
        )
        return str(resp['card'])

    def return_card(self, hand: list[str], level: str, options: list[str]) -> str:
        resp = self._request(
            {'cmd': 'return', 'request': {'hand': hand, 'level': level, 'options': options}}
        )
        return str(resp['card'])

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write(json.dumps({'cmd': 'quit'}) + '\n')
                self.proc.stdin.flush()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
