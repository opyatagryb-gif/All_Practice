"""Тесты модели: Fine-tuning BERT-Tiny."""
from pathlib import Path
import sys
import pytest

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'testing.py').exists())
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from testing import load_case,check_splits,check_metrics,check_inference,check_prediction_csv,check_notebook_graphs

@pytest.fixture(scope='module')
def case():
    return load_case(HERE,'01_bert_news_aggregator')


def test_data_and_split(case):
    report,data=case
    check_splits(report,data,chronological=False)


def test_dataset_and_model_configuration(case):
    report,data=case
    assert report['raw_count']==422937
    assert report['real_train']==30000
    assert report['extra']['pretrained']=='google/bert_uncased_L-2_H-128_A-2'
    assert report['extra']['trainable_parameters']>0


def test_heldout_metrics(case):
    report,data=case
    check_metrics(report,data)


def test_saved_model_inference(case):
    report,data=case
    check_inference(HERE,'01_bert_news_aggregator',report,data,expected_classes=4)


def test_prediction_csv(case):
    report,data=case
    check_prediction_csv(HERE,report,data)


def test_notebook_and_graphs(case):
    check_notebook_graphs(HERE,12)
