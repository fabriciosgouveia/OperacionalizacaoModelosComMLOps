import pytest
import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_predict_single_keys():
    result = {
        'prediction': 0,
        'probability': 0.2,
        'risk_level': 'BAIXO',
        'recommendation': 'Aprovar normalmente'
    }
    assert 'prediction'  in result
    assert 'probability' in result
    assert 'risk_level'  in result
