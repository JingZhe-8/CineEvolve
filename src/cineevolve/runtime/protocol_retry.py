"""Bounded same-input protocol recovery for refresh generation only."""
import hashlib
from cineevolve.errors import ProtocolError
from cineevolve.runtime.controller import CineEvolveController
from .atomic_io import atomic

class RefreshProtocolController(CineEvolveController):
    def _complete_and_parse(self, messages, *, max_tokens, parser, policy=None, seed=None):
        identity=hashlib.sha256(repr((messages,max_tokens,seed)).encode()).hexdigest()
        folder=self.refresh_protocol_root/identity
        for attempt in range(3):
            path=folder/f'attempt_{attempt}.json'
            attempt_seed=None if seed is None else (seed+attempt*1000003)%2147480000
            if path.exists():
                import json
                record=json.loads(path.read_text());raw=record['response']
                if record['seed']!=attempt_seed:raise ValueError('refresh retry seed changed')
            else:
                raw=self._policy_complete_with_infrastructure_retry(messages,max_tokens=max_tokens,policy=policy,seed=attempt_seed)
                record=dict(seed=attempt_seed,response=raw,response_sha256=hashlib.sha256(raw.encode()).hexdigest())
                atomic(path,record)
            try:
                result=parser(raw)
            except ProtocolError as exc:
                atomic(path,{**record,'status':'protocol_failed','error':str(exc)})
                if attempt==2:raise
            else:
                atomic(path,{**record,'status':'accepted'})
                return result
        raise AssertionError('unreachable')
