"""Resource-pooling numerical checks, including independent supply refitting."""
import sys
from pathlib import Path
import numpy as np
import pytest
P=Path(__file__).resolve().parents[1]/'experiments'/'hcom2'/'src'
sys.path.insert(0,str(P))
import pooling, sim


def test_supply_structure():
    c,p=sim.matrices()
    r=pooling.reference_supply(c,p)
    assert len(r)==98
    assert np.count_nonzero(r)==38
    assert np.count_nonzero(r==0)==60


def test_pool_partition_reconstructs_full_input():
    c,p=sim.matrices();r=pooling.reference_supply(c,p)
    groups=pooling.grouping(c,r,38)
    pc,pp=pooling.pool_matrices(c,p,r,groups)
    assert pc.shape==(63,39) and pp.shape==(63,39)
    assert np.isfinite(pc).all() and np.isfinite(pp).all()
    assert sum(len(g) for g in groups)==98


def test_inert_resource_pool_remains_sufficient():
    row=pooling.evaluate(38)
    assert row['pool_count']==39
    assert row['model_converged'] and row['sufficient']
    assert row['p3_log10_rmse']==pytest.approx(1.646327302821324,abs=1e-9)


def test_pooled_resource_count_is_exact():
    c,p=sim.matrices();r=pooling.reference_supply(c,p)
    for k in [1,25,30,38]:
        groups=pooling.grouping(c,r,k)
        assert len(groups)==k+1
        assert len(set(np.concatenate(groups)))==98
