"""Reproduce the exhaustive tiny-model gradient diagnostic; no corpus training."""
from pathlib import Path
import numpy as np
from ai_engine.neural.transformer import LMConfig,TransformerLM
from ai_engine.neural.gradients import central_difference,gradient_errors
from ai_engine.training.losses import token_loss
from ai_engine.storage.jsonio import write_json


def main():
    config=LMConfig(vocab_size=9,context_length=3,width=4,heads=2,layers=1,ff_multiplier=2,dtype='float64',seed=17)
    model=TransformerLM(config);x=np.array([[1,2,1]],np.int64);y=np.array([[2,1,3]],np.int64);mask=np.ones_like(x,bool)
    loss,g=token_loss(model.forward(x,training=True),y,mask);model.backward(g)
    result={'scope':'Every parameter of a 273-parameter original synthetic-ID fixture, not the corpus demo model.',
            'model_config':config.to_dict(),'finite_difference_step':1e-6,'atol':1e-7,'rtol':1e-5,'fixture_loss':float(loss),'parameters':{}}
    count=0
    for name,p in model.named_parameters():
        original=p.value;analytic=p.grad
        def objective(value):
            p.assign(value)
            return token_loss(model.forward(x),y,mask)[0]
        try:numeric=central_difference(objective,original)
        finally:p.assign(original)
        errors=gradient_errors(analytic,numeric);errors['elements']=original.size
        errors['passed']=bool(np.allclose(analytic,numeric,atol=1e-7,rtol=1e-5))
        result['parameters'][name]=errors;count+=original.size
    result['checked_elements']=count;result['passed']=all(v['passed'] for v in result['parameters'].values())
    result['max_absolute']=max(v['max_absolute'] for v in result['parameters'].values())
    result['max_normalized']=max(v['max_normalized'] for v in result['parameters'].values())
    write_json(Path('docs/reports/model_gradient_check.json'),result)
    print('Checked',count,'parameters; passed',result['passed'],'max absolute',result['max_absolute'],'max normalized',result['max_normalized'])
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
