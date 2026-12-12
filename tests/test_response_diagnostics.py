import pytest
from tools.evaluate_pilot_responses import response_diagnostics,summarize


def test_response_metrics_do_not_mistake_empty_or_alternative_for_certified_correctness():
    empty=response_diagnostics('','Four.')
    alternate=response_diagnostics('4','Four.')
    literal=response_diagnostics('Four.\n','Four.')
    assert not empty['nonempty'] and not empty['reference_exact_match']
    assert alternate['nonempty'] and not alternate['reference_exact_match']
    assert literal['reference_exact_match']
    summary=summarize([empty,alternate,literal])
    assert summary['cases']==3 and summary['nonempty_responses']==2 and summary['exact_reference_matches']==1
    assert summary['semantic_correctness'].startswith('not_scored')


def test_zero_case_results_are_missing_not_zero_accuracy():
    result=summarize([])
    assert result['exact_reference_match_rate'] is None
    with pytest.raises(ValueError):response_diagnostics('answer','')
