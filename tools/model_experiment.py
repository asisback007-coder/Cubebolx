"""Bounded local demo. Dry-run by default; --run requires a new ignored run dir.

No source collection, remote models, checkpoint overwrite, benchmark training,
or capability score. Keep all data immutable. Larger configurations are rejected
by this runner even if the underlying educational model could allocate them.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time
import numpy as np
import ai_engine
from ai_engine.data import load_local_pilot,WindowDataset
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.neural.transformer import LMConfig,TransformerLM
from ai_engine.training.optimizers import Adam
from ai_engine.training.trainer import Trainer
from ai_engine.training.evaluation import evaluate,loss_alerts
from ai_engine.inference import generate_ids
from ai_engine.storage.jsonio import loads,dumps,write_json
from ai_engine.storage.checkpoint import CheckpointManager,load_checkpoint

ROOT=Path(__file__).resolve().parents[1]


def read_config(path: Path):
    config=loads(path.read_text('utf-8'))
    required={'schema_version','purpose','dataset_inventory_sha256','model','optimizer','training','generation'}
    if set(config)!=required or type(config['schema_version']) is not int or config['schema_version']!=1 or config['purpose']!='local_synthetic_pilot_pipeline_demonstration_only':
        raise ValueError('Unknown experiment schema/purpose')
    model=LMConfig(**config['model']);train=config['training'];generation=config['generation']
    if set(train)!={'steps','batch_size','seed','clip_norm','evaluate_every','restart_at_step','wall_time_limit_seconds'}:
        raise ValueError('Unexpected training configuration')
    bounds={'steps':(1,1000),'batch_size':(1,8),'seed':(0,2**63-1),'evaluate_every':(1,1000),'restart_at_step':(0,1000),'wall_time_limit_seconds':(1,120)}
    for key,(low,high) in bounds.items():
        if type(train[key]) is not int or not low<=train[key]<=high:raise ValueError(f'Invalid or over-budget {key}')
    if not isinstance(train['clip_norm'],(int,float)) or isinstance(train['clip_norm'],bool) or not np.isfinite(train['clip_norm']) or train['clip_norm']<=0:
        raise ValueError('Invalid clipping norm')
    restart=train['restart_at_step']
    if restart and (restart>=train['steps'] or restart%train['evaluate_every']):raise ValueError('Restart must be an intermediate checkpoint step')
    if model.parameter_count>100000 or model.context_length>128 or model.vocab_size>1024 or model.layers>2:
        raise ValueError('Beyond tiny-run gate: present a new resource/data proposal before scaling')
    if set(config['optimizer'])!={'lr','beta1','beta2','eps'}:raise ValueError('Unknown optimizer fields')
    if set(generation)!={'max_new_tokens','temperature','seed'} or type(generation['max_new_tokens']) is not int or not 0<=generation['max_new_tokens']<=64:
        raise ValueError('Invalid generation configuration')
    if type(generation['seed']) is not int or not 0<=generation['seed']<2**63 or isinstance(generation['temperature'],bool) or not isinstance(generation['temperature'],(int,float)) or not np.isfinite(generation['temperature']) or generation['temperature']<0:
        raise ValueError('Invalid generation seed/temperature')
    return config


def code_version():
    package=Path(ai_engine.__file__).resolve().parent
    files=[*sorted(package.rglob('*.py')),Path(__file__).resolve()]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return {'sha256':hashlib.sha256(dumps(hashes).encode()).hexdigest(),'files':hashes}


def prepare(config):
    bundle=load_local_pilot(ROOT,expected_inventory_sha256=config['dataset_inventory_sha256'])
    tokenizer=ByteBPETokenizer.fit((text for r in bundle.records['train'] for _,text in r.turns),
        vocab_size=config['model']['vocab_size'],split='train',source_fingerprint=bundle.training_fingerprint)
    if tokenizer.vocab_size!=config['model']['vocab_size']:raise ValueError('Fitted vocabulary does not match model configuration')
    datasets={split:WindowDataset(records,tokenizer,config['model']['context_length']) for split,records in bundle.records.items()}
    versions=code_version()
    identity={'experiment_config':config,'dataset_fingerprint':bundle.fingerprint,'training_fingerprint':bundle.training_fingerprint,
              'tokenizer_fingerprint':tokenizer.fingerprint,'tokenizer':tokenizer.to_dict(),'engine_code_sha256':versions['sha256'],
              'python_version':platform.python_version(),'numpy_version':np.__version__,
              'threads':{k:os.environ.get(k,'unset') for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}}
    return bundle,tokenizer,datasets,identity,versions


def new_runtime(config):
    model=TransformerLM(LMConfig(**config['model']));opt=Adam(model.named_parameters(),**config['optimizer'])
    rng=np.random.default_rng(config['training']['seed']);trainer=Trainer(model,opt,clip_norm=config['training']['clip_norm'])
    return model,opt,rng,trainer


def model_hash(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        digest.update(name.encode());digest.update(p._value.dtype.str.encode());digest.update(dumps(list(p._value.shape)).encode());digest.update(p._value.tobytes(order='C'))
    return digest.hexdigest()


def run(config,run_directory: Path,*,resume: Path | None=None):
    allowed=(ROOT/'artifacts/model_runs').resolve();directory=Path(run_directory).resolve()
    if not directory.is_relative_to(allowed) or directory==allowed:
        raise ValueError('Use a new run directory under ignored artifacts/model_runs/')
    if directory.exists():raise FileExistsError('Run directory exists; never overwrite previous experiments')
    bundle,tok,datasets,identity,versions=prepare(config)
    model,opt,rng,trainer=new_runtime(config);train=config['training']
    if resume is not None:
        load_checkpoint(resume,model,opt,rng,expected_identity=identity)
    if opt.step_count>=train['steps']:raise ValueError('Checkpoint already reached this fixed step budget')
    start_step=opt.step_count;initial_hash=model_hash(model)
    directory.mkdir(parents=True)
    write_json(directory/'config.json',config);write_json(directory/'data_manifest.json',bundle.manifest)
    write_json(directory/'code_version.json',versions);tok.save(directory/'tokenizer.json')
    manager=CheckpointManager(directory/'checkpoints');curve=[];restarts=[];alerts=[];start=time.perf_counter()
    def budget():
        if time.perf_counter()-start>train['wall_time_limit_seconds']:
            raise TimeoutError('Run time budget exhausted; no automatic continuation')
    def inspect_and_save():
        budget();tr=evaluate(model,datasets['train'],batch_size=train['batch_size']);val=evaluate(model,datasets['validation'],batch_size=train['batch_size'])
        previous=curve[-1] if curve else None
        warnings=loss_alerts(tr['nll'],val['nll'],previous_train=previous['train_nll'] if previous else None,previous_validation=previous['validation_nll'] if previous else None)
        entry={'step':opt.step_count,'train_nll':tr['nll'],'train_perplexity':tr['perplexity'],'validation_nll':val['nll'],'validation_perplexity':val['perplexity'],'alerts':warnings}
        curve.append(entry);alerts.extend({'step':opt.step_count,'alert':a} for a in warnings)
        manager.save(model,opt,rng,identity=identity,progress={'completed_steps':opt.step_count},validation_loss=val['nll'])
        write_json(directory/'loss_curve.json',curve)
        print(f"step={opt.step_count} train_nll={tr['nll']:.6f} validation_nll={val['nll']:.6f}",flush=True)
        budget()
    try:
        inspect_and_save()
        with (directory/'training_log.jsonl').open('x',encoding='utf-8') as log:
            while opt.step_count<train['steps']:
                budget();batch=datasets['train'].sample(rng,train['batch_size'])
                step_start=time.perf_counter();record=trainer.step(batch);record['step_seconds']=time.perf_counter()-step_start
                record['window_indices']=list(batch.window_indices)
                log.write(dumps(record)+'\n');log.flush()
                alerts.extend({'step':record['step'],'alert':a} for a in record['alerts'])
                if opt.step_count%train['evaluate_every']==0 or opt.step_count==train['steps']:
                    inspect_and_save()
                if opt.step_count==train['restart_at_step']:
                    before=model_hash(model);before_rng=deepcopy(rng.bit_generator.state);before_opt=opt.state_dict()
                    probe=datasets['train'].batch([0]).inputs;predictions=model.forward(probe)
                    current=manager.pointer('latest')
                    model,opt,rng,trainer=new_runtime(config)
                    load_checkpoint(manager.directory/current['file'],model,opt,rng,expected_identity=identity)
                    event={'step':opt.step_count,'parameters_exact':model_hash(model)==before,'rng_exact':rng.bit_generator.state==before_rng,
                           'optimizer_exact':all(np.array_equal(v,opt.state_dict()['arrays'][n]) for n,v in before_opt['arrays'].items()),
                           'predictions_exact':np.array_equal(predictions,model.forward(probe))}
                    if not all(v for k,v in event.items() if k!='step'):raise RuntimeError('Restart equivalence failed')
                    restarts.append(event)
        budget();last_hash=model_hash(model)
        best=manager.pointer('best');selected,selected_opt,selected_rng,_=new_runtime(config)
        load_checkpoint(manager.directory/best['file'],selected,selected_opt,selected_rng,expected_identity=identity)
        # Test is consumed only after validation-based selection. No tuning follows.
        results={split:evaluate(selected,ds,batch_size=train['batch_size']) for split,ds in datasets.items()}
        generated=[];special=tok.special_ids
        for label,prompt in [('english_greeting','Hello.'),('arithmetic_diagnostic','What is 2 + 2?'),('hindi_encoding_diagnostic','नमस्ते'),('kannada_encoding_diagnostic','ನಮಸ್ಕಾರ')]:
            context=[special['bos'],special['user'],*tok.encode(prompt),special['eot'],special['assistant']]
            output=generate_ids(selected,context,max_new_tokens=config['generation']['max_new_tokens'],temperature=config['generation']['temperature'],
                rng=np.random.default_rng(config['generation']['seed']),stop_ids=(special['eos'],special['eot']),
                forbidden_ids=(special['pad'],special['bos'],special['system'],special['user'],special['assistant']))
            raw=tok.decode_bytes(output.new_ids,skip_special=True)
            try:decoded=raw.decode('utf-8');valid=True
            except UnicodeDecodeError:decoded=raw.decode('utf-8',errors='replace');valid=False
            generated.append({'label':label,'prompt':prompt,'generated_text':decoded,'new_ids':list(output.new_ids),'raw_bytes_hex':raw.hex(),'valid_utf8':valid,
                              'stop_reason':output.stop_reason,'context_truncations':output.context_truncations,'quality_status':'unverified_tiny_model_output_not_a_capability_score'})
        budget()
        result={'status':'completed_local_pipeline_demo','configuration':config,'identity':identity,'data_counts':bundle.manifest['counts'],
                'dataset_fingerprint':bundle.fingerprint,'parameter_count':model.config.parameter_count,'start_step':start_step,'completed_steps':opt.step_count,
                'loss_curve':curve,'best_checkpoint':best,'last_checkpoint':manager.pointer('latest'),'selected_metrics':results,'generation':generated,
                'initial_parameter_sha256':initial_hash,'last_parameter_sha256':last_hash,'selected_parameter_sha256':model_hash(selected),
                'parameters_changed':initial_hash!=last_hash,'restart_checks':restarts,'alerts':alerts,
                'wall_seconds_including_evaluation_checkpoints_generation':time.perf_counter()-start,
                'peak_process_rss_kib_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                'scope':'Local existing synthetic-pilot demonstration only. No independent capability benchmark, new source collection or competitor comparison.',
                'limitations':['English-only tiny synthetic corpus','No factual/native certification','Short 32-token context','All-token loss is not assistant-only instruction tuning','Test likelihood is not answer accuracy','No public checkpoint/data redistribution clearance']}
        write_json(directory/'result.json',result)
        return result
    except Exception as exc:
        write_json(directory/'failure.json',{'status':'failed','completed_steps':opt.step_count,'exception':type(exc).__name__,'reason':str(exc),
                                           'wall_seconds':time.perf_counter()-start,'last_valid_checkpoint':manager.pointer('latest'),
                                           'corrective_action':'Stop; inspect logs and tests before any new run. Never treat partial training as completed.'})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/tiny_pilot_demo.json')
    parser.add_argument('--run',action='store_true');parser.add_argument('--run-dir',type=Path);parser.add_argument('--resume',type=Path)
    args=parser.parse_args();config=read_config(args.config)
    if not args.run:
        bundle,tok,datasets,identity,version=prepare(config)
        print(json.dumps({'status':'preflight_only_no_model_training','config':config,'parameters':LMConfig(**config['model']).parameter_count,
            'counts':bundle.manifest['counts'],'target_tokens':{s:ds.valid_targets for s,ds in datasets.items()},'windows':{s:len(ds) for s,ds in datasets.items()},
            'tokenizer_fingerprint':tok.fingerprint,'dataset_fingerprint':bundle.fingerprint,'resource_note':'See docs/reports/numpy_cpu_baseline.json; bounded same-shape CPU test only.'},indent=2))
        if args.resume:raise ValueError('--resume requires --run and a new output directory')
    else:
        if args.run_dir is None:raise ValueError('--run requires a new --run-dir')
        result=run(config,args.run_dir,resume=args.resume)
        print('COMPLETED',result['completed_steps'],'steps; best',result['best_checkpoint']['step'],'test NLL',result['selected_metrics']['test']['nll'])


if __name__=='__main__':main()
