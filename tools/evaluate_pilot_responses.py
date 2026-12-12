"""Post-selection held-out response diagnostics, NOT semantic capability grading.

No training or tuning. Uses the saved configuration/model selected by validation,
then generates the final assistant turn of each of the 12 original synthetic test
records. Exact textual reference matching is a narrow diagnostic; alternatives
may be correct, and source references are not independently certified facts.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
from ai_engine.data import load_local_pilot
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.neural.transformer import LMConfig,TransformerLM
from ai_engine.training.optimizers import Adam
from ai_engine.storage.checkpoint import load_checkpoint,CheckpointManager
from ai_engine.storage.jsonio import loads,write_json
from ai_engine.inference import generate_ids
from tools.model_experiment import ROOT,code_version


def response_diagnostics(response: str,reference: str):
    if not isinstance(response,str) or not isinstance(reference,str) or not reference.strip():
        raise ValueError('Need a text response and nonempty reference')
    return {'nonempty':bool(response.strip()),'reference_exact_match':response.strip()==reference.strip(),
            'response_characters':len(response),'reference_characters':len(reference)}


def summarize(rows):
    count=len(rows)
    return {'cases':count,'nonempty_responses':sum(r['nonempty'] for r in rows),
            'exact_reference_matches':sum(r['reference_exact_match'] for r in rows),
            'nonempty_rate':sum(r['nonempty'] for r in rows)/count if count else None,
            'exact_reference_match_rate':sum(r['reference_exact_match'] for r in rows)/count if count else None,
            'semantic_correctness':'not_scored_requires_independent_rubrics_and_review'}


def run(directory: Path):
    saved=loads((directory/'result.json').read_text('utf-8'));config=saved['configuration'];identity=saved['identity']
    if code_version()['sha256']!=identity['engine_code_sha256']:raise ValueError('Training implementation has changed since this run')
    bundle=load_local_pilot(ROOT,expected_inventory_sha256=config['dataset_inventory_sha256'])
    tok=ByteBPETokenizer.load(directory/'tokenizer.json')
    if tok.fingerprint!=identity['tokenizer_fingerprint'] or bundle.fingerprint!=identity['dataset_fingerprint']:raise ValueError('Tokenizer/data identity mismatch')
    model=TransformerLM(LMConfig(**config['model']));optimizer=Adam(model.named_parameters(),**config['optimizer']);rng=np.random.default_rng(config['training']['seed'])
    manager=CheckpointManager(directory/'checkpoints');best=manager.pointer('best')
    load_checkpoint(manager.directory/best['file'],model,optimizer,rng,expected_identity=identity)
    cases=[];by_objective=defaultdict(list);by_subject=defaultdict(list);special=tok.special_ids
    for record in bundle.records['test']:
        if record.turns[-1][0]!='assistant':raise ValueError('Missing final assistant reference')
        prompt=[special['bos']]
        for role,content in record.turns[:-1]:prompt.extend([special[role],*tok.encode(content),special['eot']])
        prompt.append(special['assistant'])
        output=generate_ids(model,prompt,max_new_tokens=48,temperature=0.,stop_ids=(special['eos'],special['eot']),
                            forbidden_ids=(special['pad'],special['bos'],special['system'],special['user'],special['assistant']))
        raw=tok.decode_bytes(output.new_ids,skip_special=True)
        try:response=raw.decode('utf-8');valid_utf8=True
        except UnicodeDecodeError:response=raw.decode('utf-8',errors='replace');valid_utf8=False
        result=response_diagnostics(response,record.turns[-1][1])
        result.update({'id':record.id,'group':record.group,'objective':record.objective,'subject_tags':list(record.categories),
                       'reference_sha256':hashlib.sha256(record.turns[-1][1].encode()).hexdigest(),
                       'prompt_tokens':len(prompt),'prompt_cropped':len(prompt)>model.config.context_length,
                       'context_truncations':output.context_truncations,'new_ids':list(output.new_ids),'response':response,
                       'raw_bytes_hex':raw.hex(),'valid_utf8':valid_utf8,'stop_reason':output.stop_reason})
        cases.append(result);by_objective[record.objective].append(result)
        for tag in record.categories:by_subject[tag].append(result)
    report={'scope':'Original synthetic pilot test split; final-turn greedy diagnostics after validation selection. NOT independently reviewed subject/cultural/native capability accuracy.',
            'checkpoint_sha256':best['sha256'],'checkpoint_step':best['step'],'dataset_fingerprint':bundle.fingerprint,'tokenizer_fingerprint':tok.fingerprint,
            'generation_protocol':{'max_new_tokens':48,'temperature':0.,'selection':'all 12 synthetic test records, no cherry-picking','context_length':model.config.context_length},
            'overall':summarize(cases),'by_objective':{k:summarize(v) for k,v in sorted(by_objective.items())},
            'by_subject_tag':{k:summarize(v) for k,v in sorted(by_subject.items())},'cases':cases,
            'limitations':['Reference exact match is not semantic correctness','Test source labels are not factual/native certification','No Hindi/Kannada test records','Short context can crop the actual question/history','No model update or configuration selection follows these test results']}
    write_json(directory/'response_diagnostics.json',report)
    write_json(ROOT/'docs/reports/heldout_response_diagnostics.json',report)
    print(report['overall']);print('Cropped prompts:',sum(c['prompt_cropped'] for c in cases))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_directory',type=Path)
    args=parser.parse_args();run(args.run_directory)
