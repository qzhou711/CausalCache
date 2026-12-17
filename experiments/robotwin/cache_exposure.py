"""Opt-in closed-loop cache exposure experiment; no extra model evaluations."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch


def active_chunks(mode, count):
    if count < 1 or mode not in ('full', 'single', 'consecutive', 'spaced', 'all'):
        raise ValueError('invalid exposure schedule')
    if mode == 'all':
        return None
    return {'full': [], 'single': [0], 'consecutive': list(range(count)),
            'spaced': list(range(0, 2*count, 2))}[mode]


class CacheExposure:
    def __init__(self, config):
        self.config = config
        self.root = Path(config['output'])
        self.root.mkdir(parents=True, exist_ok=True)
        self.record = None

    @classmethod
    def from_environment(cls):
        name = os.environ.get('ROBOTWIN_CACHE_EXPOSURE_CONFIG')
        return cls(json.loads(Path(name).read_text())) if name else None

    def begin(self, episode):
        if self.record is not None:
            raise RuntimeError('previous exposure episode not finalized')
        self.record = self.config['episodes'][episode]
        if self.record['episode_idx'] != episode:
            raise ValueError('exposure index mismatch')
        self.events = []
        self.enabled = False
        self.reference = None
        self.initial = None

    def before(self, kwargs, env_step):
        if env_step % 24:
            raise ValueError('exposure requires replan_steps=24')
        chunk = env_step // 24
        schedule = active_chunks(self.record['mode'], self.record['count'])
        self.enabled = schedule is None or chunk in schedule
        kwargs['residual_cache_enabled'] = self.enabled
        self.reference = None
        checks = {}
        # All arms start at chunk zero. Only the Full arm remains on the reference
        # trajectory thereafter; enforcing equality after treatment would be wrong.
        source_name = self.record['samples'].get(str(env_step))
        initial_path = self.record.get('initial_path')
        if chunk == 0 and self.record['mode'] != 'full' and initial_path:
            source_name = initial_path
        if source_name and (chunk == 0 or self.record['mode'] == 'full'):
            bank = Path(self.config['bank'])
            self.reference = torch.load(bank/source_name, map_location='cpu', weights_only=False)
            context = torch.load(bank/self.reference['context_path'], map_location='cpu', weights_only=False)
            for key in ('input_image', 'proprio', 'initial_action_noise', 'context', 'context_mask'):
                ref = context[key] if key.startswith('context') else self.reference[key]
                a, b = kwargs[key].detach().float().cpu(), ref.float()
                if a.shape != b.shape:
                    raise ValueError(f'exposure reference shape mismatch: {key}')
                checks[key] = float((a-b).abs().max())
            if any(checks.values()):
                raise RuntimeError(f'exposure prefix mismatch: {checks}')
        if chunk == 0 and not checks and self.record['mode'] != 'full':
            raise ValueError('missing initial reference')
        if chunk == 0 and self.record['mode'] == 'full' and initial_path:
            template = torch.load(Path(self.config['bank'])/self.record['template'],map_location='cpu',weights_only=False)
            self.initial = {**template, 'env_step':0, 'chunk_idx':0}
            for key in ('input_image','proprio','initial_action_noise'):
                self.initial[key] = kwargs[key].detach().cpu().clone()
        self.event = dict(env_step=env_step, cached=self.enabled, input_max_abs=checks)

    def after(self, prediction):
        stats = prediction.get('residual_cache_stats', {})
        cached = int(stats.get('num_cached_blocks', 0))
        expected = self.config['budget'] if self.enabled else 0
        if cached != expected or stats.get('num_fallback_blocks', 0) or stats.get('num_skipped_blocks', 0):
            raise RuntimeError(f'exposure budget/fallback mismatch: {stats}')
        if self.enabled and stats.get('num_total_blocks') != 300:
            raise ValueError('changed NFE/layer schedule')
        self.event['cached_blocks'] = cached
        if self.initial is not None:
            self.initial['target_action'] = prediction['action'].detach().cpu().clone()
            path = Path(self.record['initial_path']);path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix('.tmp');torch.save(self.initial,tmp);tmp.replace(path)
            self.initial = None
        if self.reference is not None:
            target = self.reference['target_action'].float()
            if self.enabled:
                target = torch.load(self.record['cached_target'], map_location='cpu', weights_only=False)
            difference = float((prediction['action'].detach().float().cpu()-target).abs().max())
            self.event['reference_action_max_abs'] = difference
            if difference > (2e-6 if self.enabled else 0):
                raise RuntimeError(f'exposure reference action differs: {difference}')
        self.events.append(self.event)

    def finish(self, success, executed_steps):
        if self.record is None:
            raise RuntimeError('exposure episode not initialized')
        cached_events = [e for e in self.events if e['cached']]
        commands = sum(max(0, min(24, executed_steps-e['env_step'])) for e in cached_events)
        row = dict(episode_idx=self.record['episode_idx'], source_episode_idx=self.record['source_episode_idx'],
                   mode=self.record['mode'], count=self.record['count'], success=bool(success),
                   source_success=self.record['source_success'], executed_steps=int(executed_steps),
                   chunks=self.events, cached_chunks=len(cached_events), cached_commands=commands,
                   source_horizon=self.record['source_horizon'])
        path = self.root/f'episode{self.record["episode_idx"]:04d}.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(row, indent=2)+'\n')
        tmp.replace(path)
        self.record = None
