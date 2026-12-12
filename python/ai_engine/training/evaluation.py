"""Token-weighted held-out NLL diagnostics, NOT subject correctness scores."""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
from ai_engine.data.batches import WindowDataset
from .losses import cross_entropy


REQUIRED_CAPABILITIES=('mathematics','physics','chemistry','biology','programming','logical_reasoning',
                       'general_knowledge','english_comprehension','hindi','kannada','instruction_following','multi_turn_conversations')


def _summary(nll_sum: float,count: int,records: set[str]):
    if count==0:return {'status':'not_evaluated','records':0,'target_tokens':0,'nll':None,'perplexity':None}
    mean=nll_sum/count
    perplexity=math.exp(mean) if mean<math.log(np.finfo(float).max) else None
    return {'status':'token_likelihood_only','records':len(records),'target_tokens':count,'nll':mean,'perplexity':perplexity}


def evaluate(model,dataset: WindowDataset,*,batch_size: int=4):
    if any(m.state!='idle' for m in model.modules()):raise ValueError('Evaluation requires an idle model')
    total=0.;count=0;records=set();objectives=defaultdict(lambda:[0.,0,set()]);subjects=defaultdict(lambda:[0.,0,set()])
    for batch in dataset.sequential_batches(batch_size):
        logits=model.forward(batch.inputs)
        selected=logits[batch.mask];targets=batch.targets[batch.mask]
        loss,_=cross_entropy(selected,targets,reduction='none',upstream=np.ones(len(targets),dtype=model.dtype))
        cursor=0
        for row,window in enumerate(batch.window_indices):
            record_index,_,_=dataset.windows[window];record=dataset.records[record_index]
            number=int(batch.mask[row].sum())
            amount=float(loss[cursor:cursor+number].sum(dtype=np.float64));cursor+=number
            total+=amount;count+=number;records.add(record.id)
            for mapping,names in [(objectives,[record.objective]),(subjects,record.categories)]:
                for name in names:
                    entry=mapping[name];entry[0]+=amount;entry[1]+=number;entry[2].add(record.id)
    if count!=dataset.valid_targets:raise RuntimeError('Evaluation target coverage mismatch')
    scope=('Assistant content and assistant EOT only; no user/system/role/EOS/padding targets.' if dataset.objective=='assistant'
           else 'All framed next-token targets, including prompt/role tokens.')
    return {'split':dataset.split,'objective':dataset.objective,'scope':scope+' Objective/category likelihood is not answer accuracy.',
            **_summary(total,count,records),'by_objective':{k:_summary(*v) for k,v in sorted(objectives.items())},
            'by_subject_tag':{k:_summary(*v) for k,v in sorted(subjects.items())},
            'capability_evaluation':{k:{'status':'not_evaluated','reason':'No independent rights-cleared, native/subject-reviewed capability test was authored or run. Pilot likelihood is not capability accuracy.'} for k in REQUIRED_CAPABILITIES}}


def loss_alerts(train_nll: float,validation_nll: float,*,previous_train: float | None=None,previous_validation: float | None=None):
    if not np.isfinite([train_nll,validation_nll]).all():raise FloatingPointError('Nonfinite evaluation loss')
    warnings=[]
    if validation_nll-train_nll>.5:warnings.append('large_train_validation_gap')
    if previous_train is not None and previous_validation is not None:
        if train_nll<previous_train and validation_nll>previous_validation:warnings.append('possible_overfitting_train_down_validation_up')
        if validation_nll>previous_validation+1:warnings.append('validation_loss_spike')
    return warnings
