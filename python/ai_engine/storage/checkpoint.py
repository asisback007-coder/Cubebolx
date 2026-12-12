"""Single-file atomic, checksummed JSON + NPY checkpoints, never pickle.

Only this tiny-engine format is accepted. Arrays are shape/dtype/finite-validated
against a live model BEFORE any state is replaced. Hashes detect corruption, not
malicious authorship. Local single-writer use only; no arbitrary object loading.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
from io import BytesIO
from pathlib import Path
import re
import zipfile
import numpy as np
from .jsonio import dumps,loads,atomic_bytes,write_json

MAX_BYTES=64*1024*1024


def _hash(content):
    return hashlib.sha256(content).hexdigest()


def _progress(progress,step):
    if not isinstance(progress,dict) or progress.get('completed_steps')!=step or type(progress.get('completed_steps')) is not int:
        raise ValueError('Checkpoint progress must match optimizer step')
    dumps(progress)


def save_checkpoint(path,model,optimizer,rng,*,identity: dict,progress: dict):
    path=Path(path)
    if tuple(optimizer.parameters)!=model.named_parameters():raise ValueError('Optimizer and checkpoint must use the same model objects')
    if not isinstance(identity,dict) or not identity:raise ValueError('A nonempty checkpoint identity is required')
    if path.exists():raise FileExistsError('Immutable checkpoint path already exists')
    if any(m.state!='idle' for m in model.modules()) or any(p._grad_valid for _,p in model.named_parameters()):
        raise ValueError('Checkpoint only at an idle optimizer-step boundary, not mid-accumulation')
    if type(rng.bit_generator) is not np.random.PCG64:
        raise ValueError('Checkpoint format currently supports owned PCG64 RNG only')
    _progress(progress,optimizer.step_count)
    opt=optimizer.state_dict();optimizer.validate_state(opt)
    model_state=model.state_dict();model.validate_state(model_state)
    arrays={**{'model/'+n:a for n,a in model_state.items()},**{'optimizer/'+n:a for n,a in opt['arrays'].items()}}
    meta={'format_version':1,'model_config':model.config.to_dict(),'optimizer_config':optimizer.config(),
          'optimizer_step':optimizer.step_count,'rng_state':deepcopy(rng.bit_generator.state),
          'identity':identity,'progress':progress,'arrays':[]}
    buffer=BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_STORED) as archive:
        for index,(key,array) in enumerate(arrays.items()):
            content=BytesIO();np.save(content,array,allow_pickle=False);payload=content.getvalue()
            member=f'a{index:05d}.npy'
            meta['arrays'].append({'key':key,'member':member,'sha256':_hash(payload),'shape':list(array.shape),'dtype':array.dtype.str})
            archive.writestr(member,payload)
        archive.writestr('metadata.json',dumps(meta).encode('utf-8'))
    content=buffer.getvalue()
    if len(content)>MAX_BYTES:raise ValueError('Checkpoint exceeds tiny-engine file budget')
    atomic_bytes(path,content)
    return {'file':path.name,'sha256':_hash(content),'bytes':len(content),'step':optimizer.step_count}


def load_checkpoint(path,model,optimizer,rng,*,expected_identity: dict):
    path=Path(path)
    if tuple(optimizer.parameters)!=model.named_parameters():raise ValueError('Optimizer and checkpoint must use the same model objects')
    if not isinstance(expected_identity,dict) or not expected_identity:raise ValueError('Expected checkpoint identity is required')
    if path.stat().st_size>MAX_BYTES:raise ValueError('Checkpoint exceeds byte budget')
    if type(rng.bit_generator) is not np.random.PCG64:raise ValueError('PCG64 RNG required')
    expected_arrays={**{'model/'+n:p._value for n,p in model.named_parameters()},
                     **{'optimizer/'+n:a for n,a in optimizer.state_dict()['arrays'].items()}}
    with zipfile.ZipFile(BytesIO(path.read_bytes())) as archive:
        entries=archive.infolist();names=[e.filename for e in entries]
        if len(set(names))!=len(names) or sum(e.file_size for e in entries)>MAX_BYTES or any(e.compress_type!=zipfile.ZIP_STORED for e in entries):
            raise ValueError('Duplicated/compressed/oversized checkpoint members')
        if 'metadata.json' not in names or archive.getinfo('metadata.json').file_size>2_000_000:
            raise ValueError('Missing or oversized checkpoint metadata')
        meta=loads(archive.read('metadata.json').decode('utf-8'))
        keys={'format_version','model_config','optimizer_config','optimizer_step','rng_state','identity','progress','arrays'}
        if not isinstance(meta,dict) or set(meta)!=keys or type(meta['format_version']) is not int or meta['format_version']!=1:
            raise ValueError('Unsupported checkpoint schema')
        if meta['model_config']!=model.config.to_dict() or meta['optimizer_config']!=optimizer.config() or dumps(meta['identity'])!=dumps(expected_identity):
            raise ValueError('Checkpoint model/optimizer/data/tokenizer identity mismatch')
        if type(meta['optimizer_step']) is not int or not 0<=meta['optimizer_step']<=100_000_000:
            raise ValueError('Invalid optimizer step')
        _progress(meta['progress'],meta['optimizer_step'])
        descriptors=meta['arrays']
        if not isinstance(descriptors,list) or len(descriptors)!=len(expected_arrays):raise ValueError('Unexpected array count')
        if {d['key'] for d in descriptors}!=set(expected_arrays) or len({d['member'] for d in descriptors})!=len(descriptors):
            raise ValueError('Unexpected/repeated array descriptors')
        if set(names)!={'metadata.json',*(d['member'] for d in descriptors)}:raise ValueError('Unexpected archive entries')
        restored={}
        for descriptor in descriptors:
            key,member=descriptor['key'],descriptor['member'];template=expected_arrays[key]
            if not re.fullmatch(r'a\d{5}\.npy',member) or descriptor['shape']!=list(template.shape) or descriptor['dtype']!=template.dtype.str:
                raise ValueError('Checkpoint array schema mismatch')
            payload=archive.read(member)
            if _hash(payload)!=descriptor['sha256']:raise ValueError('Checkpoint array checksum mismatch')
            # Inspect header BEFORE allocation, so forged huge shapes cannot allocate.
            stream=BytesIO(payload)
            if np.lib.format.read_magic(stream)!=(1,0):raise ValueError('Unsupported NPY format')
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream,max_header_size=10000)
            if shape!=template.shape or dtype!=template.dtype or dtype.hasobject or fortran or len(payload)-stream.tell()!=template.nbytes:
                raise ValueError('Invalid NPY array shape/dtype/size')
            array=np.load(BytesIO(payload),allow_pickle=False,max_header_size=10000)
            if not np.isfinite(array).all():raise ValueError('Nonfinite checkpoint state')
            restored[key]=array
    # Validate everything, including RNG, without changing live objects.
    model_state=model.validate_state({k.removeprefix('model/'):v for k,v in restored.items() if k.startswith('model/')})
    opt_state=optimizer.validate_state({'config':meta['optimizer_config'],'step_count':meta['optimizer_step'],
                                      'arrays':{k.removeprefix('optimizer/'):v for k,v in restored.items() if k.startswith('optimizer/')}})
    test_rng=np.random.PCG64(0);test_rng.state=deepcopy(meta['rng_state'])
    model.load_state_dict(model_state);optimizer.load_state_dict(opt_state)
    rng.bit_generator.state=deepcopy(test_rng.state)
    return deepcopy(meta['progress'])


class CheckpointManager:
    """Immutable step files; latest/best pointers. Worse scores never replace best."""
    def __init__(self,directory: Path):
        self.directory=Path(directory)

    def pointer(self,name: str):
        if name not in {'latest','best'}:raise ValueError('Unknown checkpoint pointer')
        path=self.directory/(name+'.json')
        if not path.exists():return None
        data=loads(path.read_text('utf-8'))
        if not re.fullmatch(r'step_\d{6,9}\.npz',data['file']):raise ValueError('Invalid checkpoint filename')
        target=self.directory/data['file']
        if not target.resolve().is_relative_to(self.directory.resolve()):raise ValueError('Checkpoint pointer escapes its directory')
        if not target.is_file() or target.stat().st_size>MAX_BYTES or _hash(target.read_bytes())!=data['sha256']:
            raise ValueError('Checkpoint pointer checksum failure')
        return data

    def save(self,model,optimizer,rng,*,identity,progress,validation_loss: float):
        if not isinstance(validation_loss,(int,float)) or isinstance(validation_loss,bool) or not np.isfinite(validation_loss) or validation_loss<0:
            raise ValueError('A finite nonnegative validation loss is required')
        identity_hash=_hash(dumps(identity).encode())
        best=self.pointer('best');latest=self.pointer('latest')
        for p in [best,latest]:
            if p is not None and p['identity_sha256']!=identity_hash:raise ValueError('Checkpoint directory belongs to a different run identity')
        if latest is not None and optimizer.step_count<=latest['step']:
            raise ValueError('Checkpoint step must advance latest; use a new directory for a branched resume')
        filename=f'step_{optimizer.step_count:06d}.npz'
        record=save_checkpoint(self.directory/filename,model,optimizer,rng,identity=identity,progress=progress)
        record.update({'validation_loss':float(validation_loss),'identity_sha256':identity_hash})
        write_json(self.directory/'latest.json',record)
        if best is None or validation_loss<best['validation_loss']:
            write_json(self.directory/'best.json',record)
        return record
