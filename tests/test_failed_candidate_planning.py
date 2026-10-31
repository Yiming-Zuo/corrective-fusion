import numpy as np
import pytest
from corrective_fusion.physical.calibration import Candidate
from corrective_fusion.physical.statistics import Interval
from corrective_fusion.physical.inference import nested_adoption
from corrective_fusion.physical_workflow import planning_outcome

@pytest.mark.parametrize('failed', ['ss','mv','both'])
def test_failed_fit_skips_planning_and_keeps_valid_nested_fallback(failed):
    candidates={name:Candidate(name,np.zeros(0),status='undecided_all_grid_items_failed' if name in (( 'ss','mv') if failed=='both' else (failed,)) else 'ok') for name in ('base','ss','mv')}
    visited=[]
    for name,c in candidates.items():
        p=planning_outcome(c,lambda name=name: (visited.append(name) or {'status':'ok','n_star':128}))
        assert (p['n_star'] is None)==(c.status!='ok')
    class Joint:
        status='ok'
        timings={}
        def difference_interval(self,a,b):
            assert candidates[a].status=='ok'
            return Interval(-2,-1)
    result=nested_adoption(candidates,Joint())
    expected={'ss':('base','mv'),'mv':('ss','ss'),'both':('base','base')}[failed]
    assert (result['baseline'],result['multiview'])==expected
    assert set(visited)=={name for name,c in candidates.items() if c.status=='ok'}
    assert result['costs_retained']

def test_planning_input_error_is_retained_without_replacing_nstar():
    c=Candidate('ss',np.zeros(0))
    def malformed(): raise ValueError('missing fold coefficients')
    result=planning_outcome(c,malformed)
    assert result['n_star'] is None and result['status']=='planning_unresolved'
    assert 'missing fold' in result['reason']
