"""Тесты модели: Рекуррентная нейронная сеть (RNN)."""
from pathlib import Path
import sys
import pytest

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'testing.py').exists())
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from testing import load_case,check_splits,check_metrics,check_inference,check_prediction_csv,check_notebook_graphs

@pytest.fixture(scope='module')
def case():
    return load_case(HERE,'03_rnn_jena_climate')


def test_data_and_split(case):
    report,data=case
    check_splits(report,data,chronological=True)


def test_dataset_and_model_configuration(case):
    report,data=case
    assert report['raw_count']>=400000
    assert report['extra']['window']==24
    assert report['extra']['sigma']>0
    assert report['extra']['target_unit']=='°C'


def test_heldout_metrics(case):
    report,data=case
    check_metrics(report,data)


def test_saved_model_inference(case):
    report,data=case
    check_inference(HERE,'03_rnn_jena_climate',report,data,expected_classes=None)


def test_prediction_csv(case):
    report,data=case
    check_prediction_csv(HERE,report,data)


def test_notebook_and_graphs(case):
    check_notebook_graphs(HERE,12)
