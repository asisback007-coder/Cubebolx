"""Fail-closed loader for ONE explicit policy: existing synthetic local demo.

No collection, split rewriting or general source approval. All external-source
records (including MBPP) are excluded from model inputs. The caller must supply
the SHA-256 of the already-reviewed output inventory. A policy change requires
new code/review, not a permissive CLI flag.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import unicodedata
from ai_engine.storage.jsonio import loads, dumps


POLICY = 'existing-synthetic-local-demo-v1'
SOURCE = 'cubebolx_original_synthetic_v1'
LICENSE = 'LicenseRef-Original-Synthetic-Local-Pilot'
ALLOWED_REVIEWS = {'self_reviewed_nonfactual','prompt_grounded','arithmetic_checked','language_edit_self_reviewed'}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _inside(root: Path, relative: str) -> Path:
    if not isinstance(relative,str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('Unsafe data path')
    p=(root/relative).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError('Data path escapes root')
    return p


def _read(path: Path, limit=4_000_000) -> bytes:
    if path.stat().st_size>limit:
        raise ValueError('Input exceeds pilot file budget')
    return path.read_bytes()


@dataclass(frozen=True)
class PilotRecord:
    id: str
    group: str
    split: str
    objective: str
    categories: tuple[str,...]
    language: str
    turns: tuple[tuple[str,str],...]
    record_sha256: str

    def messages(self):
        return [{'role':role,'content':text} for role,text in self.turns]


@dataclass(frozen=True)
class PilotBundle:
    records: dict[str,tuple[PilotRecord,...]]
    manifest: dict
    fingerprint: str
    training_fingerprint: str


def load_local_pilot(root: Path, *, expected_inventory_sha256: str) -> PilotBundle:
    root=Path(root).resolve()
    if not re.fullmatch('[0-9a-f]{64}',expected_inventory_sha256):
        raise ValueError('An explicit reviewed output-inventory hash is required')
    inventory_bytes=_read(root/'data/manifests/output_inventory.json')
    if sha256(inventory_bytes)!=expected_inventory_sha256:
        raise ValueError('Dataset inventory version mismatch')
    inventory=loads(inventory_bytes.decode('utf-8'))
    entries=inventory['files']
    if len({e['path'] for e in entries})!=len(entries):
        raise ValueError('Repeated inventory path')
    files={}
    # Verify all registered bytes, not just a conveniently selected train file.
    total=0
    for e in entries:
        path=_inside(root,e['path']);content=_read(path);total+=len(content)
        if total>16_000_000 or len(content)!=e['bytes'] or sha256(content)!=e['sha256']:
            raise ValueError('Registered pilot artifact integrity/budget failure')
        files[e['path']]=content
    held={loads(line)['id'] for line in files['data/quarantine/review_records.jsonl'].decode('utf-8').splitlines()}
    rows=[];ids=set();groups=defaultdict(set);original_groups=defaultdict(set);content_splits=defaultdict(set)
    actual_shards={str(p.relative_to(root)) for p in (root/'data/splits').glob('*/*.jsonl')}
    registered_shards={p for p in files if p.startswith('data/splits/') and p.endswith('.jsonl')}
    if actual_shards!=registered_shards or not registered_shards:
        raise ValueError('Unregistered or missing split shard')
    for relative in sorted(registered_shards):
        path=Path(relative);split=path.stem;objective=path.parent.name
        if split not in {'train','validation','test'}:
            raise ValueError('Unknown split')
        for line in files[relative].decode('utf-8').splitlines():
            row=loads(line)
            if row['id'] in ids or row['id'] in held or row['split']!=split or row['objective']!=objective:
                raise ValueError('ID, holdout or shard mismatch')
            if row.get('source_split',split)!=split:
                raise ValueError('Official source holdout violation')
            ids.add(row['id']);groups[row['leakage_group']].add(split);original_groups[row['group_id']].add(split)
            normalized=[(m['role'],unicodedata.normalize('NFC',m['content']).strip()) for m in row['messages']]
            content_splits[dumps(normalized)].add(split)
            rows.append((row,sha256(line.encode('utf-8'))))
    if any(len(partitions)>1 for mapping in [groups,original_groups,content_splits] for partitions in mapping.values()):
        raise ValueError('Cross-split family or exact-content leakage')
    registry=loads(_read(root/'data/manifests/source_registry.json').decode('utf-8'))
    source=next(s for s in registry['sources'] if s['id']==SOURCE)
    if source['approved_for_reuse'] is not True or source['license_id']!=LICENSE or source['origin']!='synthetic':
        raise ValueError('Local-pilot source approval changed')
    selected={s:[] for s in ['train','validation','test']};seed_cache={}
    for row,checksum in rows:
        if row['provenance']['source_id']!=SOURCE:
            continue  # Explicit exclusion, not permission inferred from a license name.
        if row['origin']!='synthetic' or row['ai_generated'] is not True or row['generation_scope']!='all_messages':
            raise ValueError('Local demonstration requires synthetic-origin labeling')
        if row['license']['id']!=LICENSE or row['license']['scope']!='local_pilot_only':
            raise ValueError('Unexpected local rights scope')
        validation=row['validation']
        if validation.get('profile')!='local-pilot-v1' or validation.get('structural_checks')!='passed' or validation.get('license_gate')!='passed_for_recorded_scope':
            raise ValueError('Pilot gates are not satisfied')
        if row['verification']['status'] not in ALLOWED_REVIEWS or row['language']!='en':
            raise ValueError('Unreviewed content or unexpected language in existing pilot')
        info=row['provenance'];path=_inside(root,info['raw_path'])
        if not path.is_relative_to(root/'data/synthetic'):
            raise ValueError('Unexpected seed path')
        if path not in seed_cache:
            raw=_read(path);seed_cache[path]=(sha256(raw),[loads(line) for line in raw.decode('utf-8').splitlines()])
        digest,seeds=seed_cache[path]
        if digest!=info['raw_sha256']:
            raise ValueError('Synthetic seed version changed')
        index=info['locator']['line']
        if type(index) is not int or not 1<=index<=len(seeds):
            raise ValueError('Invalid seed locator')
        seed=seeds[index-1]
        expected=[{'role':m['role'],'content':unicodedata.normalize('NFC',m['content'].replace('\r\n','\n').replace('\r','\n')).strip()} for m in seed['messages']]
        if seed['id']!=row['id'] or row['messages']!=expected:
            raise ValueError('Selected messages do not reconstruct from seed')
        selected[row['split']].append(PilotRecord(row['id'],row['leakage_group'],row['split'],row['objective'],tuple(row['categories']),row['language'],tuple((m['role'],m['content']) for m in row['messages']),checksum))
    if any(not records for records in selected.values()):
        raise ValueError('Local demo needs nonempty original train/validation/test splits')
    records={s:tuple(sorted(v,key=lambda r:r.id)) for s,v in selected.items()}
    manifest={'policy':POLICY,'output_inventory_sha256':expected_inventory_sha256,
              'selected_records':{s:[{'id':r.id,'group':r.group,'sha256':r.record_sha256} for r in rr] for s,rr in records.items()},
              'counts':{s:len(v) for s,v in records.items()},'all_pilot_counts':dict(Counter(row['split'] for row,_ in rows)),
              'excluded_external_records':sum(row['provenance']['source_id']!=SOURCE for row,_ in rows),'held_excluded':len(held),
              'rights':'local-only existing synthetic pilot; not public redistribution or factual certification',
              'data_version':'pilot-v1','benchmark_records_included':0}
    fingerprint=sha256(dumps(manifest).encode())
    train_fingerprint=sha256(dumps({'policy':POLICY,'records':manifest['selected_records']['train']}).encode())
    return PilotBundle(records,manifest,fingerprint,train_fingerprint)
