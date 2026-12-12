from copy import deepcopy
from pathlib import Path
import json
import pytest
from tools.model_experiment import read_config,prepare,run,ROOT


@pytest.mark.local_pilot
def test_configuration_and_preflight_do_not_train_or_change_data():
    config=read_config(ROOT/'configs/tiny_pilot_demo.json')
    bundle,tok,datasets,identity,version=prepare(config)
    assert config['training']['steps']==200 and tok.vocab_size==384
    assert bundle.manifest['counts']=={'train':101,'validation':15,'test':12}
    assert datasets['train'].valid_targets==13234
    assert identity['tokenizer_fingerprint']==tok.fingerprint
    assert len(version['sha256'])==64


def test_large_or_ambiguous_configuration_rejected(tmp_path):
    config=json.loads((ROOT/'configs/tiny_pilot_demo.json').read_text())
    for section,key,value in [('model','width',1024),('training','steps',100000),('training','batch_size',64),
                              ('training','restart_at_step',49),('model','dtype','float16'),('training','seed',True)]:
        bad=deepcopy(config);bad[section][key]=value;path=tmp_path/'config.json';path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):read_config(path)


def test_run_cannot_write_outside_ignored_run_area(tmp_path):
    config=read_config(ROOT/'configs/tiny_pilot_demo.json')
    with pytest.raises(ValueError,match='ignored'):run(config,tmp_path/'not-an-approved-output')
    assert not (tmp_path/'not-an-approved-output').exists()
