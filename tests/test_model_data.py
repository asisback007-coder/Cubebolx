from pathlib import Path
from dataclasses import replace
import hashlib
import shutil
import numpy as np
import pytest
from ai_engine.data import load_local_pilot,WindowDataset
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.data.pilot import PilotRecord

ROOT=Path(__file__).resolve().parents[1]
RELEASE='71599e35bd15c5f8a25c0926644d165fcfe13f1f195ca7b68b21607dda6b27ac'


@pytest.mark.local_pilot
def test_readonly_pilot_loader_and_train_only_fingerprint():
    paths=list((ROOT/'data').rglob('*'));before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    data=load_local_pilot(ROOT,expected_inventory_sha256=RELEASE)
    assert data.manifest['counts']=={'train':101,'validation':15,'test':12}
    assert data.manifest['all_pilot_counts']=={'train':192,'validation':21,'test':16}
    assert data.manifest['excluded_external_records']==101
    assert data.manifest['held_excluded']==32
    assert all(not r.id.startswith('mbpp-') for rr in data.records.values() for r in rr)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in before.items())
    with pytest.raises(ValueError):load_local_pilot(ROOT,expected_inventory_sha256='0'*64)


@pytest.mark.local_pilot
def test_pilot_tampering_rejected(tmp_path):
    shutil.copytree(ROOT/'data',tmp_path/'data')
    path=tmp_path/'data/splits/conversation/train.jsonl';path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='integrity'):load_local_pilot(tmp_path,expected_inventory_sha256=RELEASE)


def test_batch_boundaries_padding_and_target_coverage():
    records=tuple(PilotRecord(str(i),str(i),'train','conversation',('test',),'en',(('user',s),('assistant','ok')),str(i)) for i,s in enumerate(['x','abcdef'*4]))
    tok=ByteBPETokenizer();ds=WindowDataset(records,tok,context=8)
    counts={i:[] for i in range(len(records))}
    for batch in ds.sequential_batches(3):
        for row,window in enumerate(batch.window_indices):
            record,start,count=ds.windows[window]
            assert not batch.mask[row,count:].any()
            assert (batch.inputs[row,count:]==0).all() and (batch.targets[row,count:]==0).all()
            counts[record].extend(batch.targets[row,:count].tolist())
    for i,seq in enumerate(ds.sequences):assert counts[i]==list(seq[1:])
    assert ds.valid_targets==sum(len(seq)-1 for seq in ds.sequences)
    a=ds.sample(np.random.default_rng(5),4);b=ds.sample(np.random.default_rng(5),4)
    np.testing.assert_array_equal(a.inputs,b.inputs)
    val=WindowDataset(tuple(replace(r,split='validation') for r in records),tok,8)
    with pytest.raises(ValueError):val.sample(np.random.default_rng(5),2)
    with pytest.raises(ValueError):WindowDataset((records[0],replace(records[1],split='test')),tok,8)
