"""Тесты модели: Логистическая регрессия."""
from pathlib import Path
import sys
import pytest

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'testing.py').exists())
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from testing import load_case,check_splits,check_metrics,check_inference,check_prediction_csv,check_notebook_graphs

@pytest.fixture(scope='module')
def case():
    return load_case(HERE,'02_logistic_regression')


def test_data_and_split(case):
    report,data=case
    check_splits(report,data,chronological=False)


def test_dataset_and_model_configuration(case):
    report,data=case
    assert report['raw_count']==235795
    assert report['extra']['dataset']=='PhiUSIIL Phishing URL (UCI)'
    assert report['extra']['model_type']=='logistic'
    assert report['labels']==['Легитимный', 'Фишинговый']



def test_heldout_metrics(case):
    report,data=case
    check_metrics(report,data)


def test_saved_model_inference(case):
    report,data=case
    check_inference(HERE,'02_logistic_regression',report,data,expected_classes=2)


def test_prediction_csv(case):
    report,data=case
    check_prediction_csv(HERE,report,data)


def test_notebook_and_graphs(case):
    check_notebook_graphs(HERE,16)
