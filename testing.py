"""Проверки независимого Test и повторного инференса. Используется восемью test_model.py."""
from pathlib import Path
import os, json, base64, hashlib, io, re, tempfile
import numpy as np
import pytest
from ml_utils import scores


def load_case(folder, key):
    root=Path(folder).resolve()
    report=root/'report.json'; data=root/'evaluation.npz'
    if not (report.exists() and data.exists()):
        pytest.fail('Нет результатов. Сначала необходимо выполнить сборку для GitHub.')
    r=json.loads(report.read_text(encoding='utf-8'))
    assert r['key']==key
    with np.load(data,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    return r,d


def check_splits(r,d, *, chronological=False):
    tr,va,te=(d[k] for k in ('train_ids','val_ids','test_ids'))
    assert len(tr)==r['real_train'] and len(va)==r['validation'] and len(te)==r['test']
    assert len(tr)==len(set(tr.tolist())) and len(va)==len(set(va.tolist())) and len(te)==len(set(te.tolist()))
    assert not set(tr.tolist()) & set(te.tolist())
    assert not set(tr.tolist()) & set(va.tolist())
    assert not set(va.tolist()) & set(te.tolist())
    assert r['raw_count']>=30000 and r['extra']['cleaned']>=30000
    assert r['fit_count']==r['real_train']>=30000 and r['synthetic']==0
    assert len(d['parents'])==0
    assert len(te)>0 and len(tr)>0
    assert len(tr)+len(va)+len(te)<=r['extra']['cleaned']
    assert r['extra']['cleaned']<=r['raw_count']
    assert r.get('sources') and all(v['bytes']>0 and re.fullmatch(r'[0-9a-f]{64}',v['sha256']) for v in r['sources'].values())
    if r['key'] in ('01_linear_regression','02_logistic_regression','01_fcn_bank_marketing','01_bert_news_aggregator'):
        group_sets=[]
        for k,ids in zip(('train','val','test'),(tr,va,te)):
            g=d[k+'_groups']; assert len(g)==len(ids); group_sets.append(set(g.tolist()))
        assert all(not (group_sets[i]&group_sets[j]) for i in range(3) for j in range(i+1,3))
    if chronological:
        window=r['extra']['window']
        assert tr.max()<va.min()-window and va.max()<te.min()-window
        assert np.all(np.diff(tr)>0) and np.all(np.diff(va)>0) and np.all(np.diff(te)>0)


def check_metrics(r,d):
    y,pred,prob,base=(d[k] for k in ('y','pred','prob','baseline'))
    assert y.ndim==pred.ndim==base.ndim==1
    assert len(y)==len(pred)==len(base)==r['test']
    assert np.isfinite(y).all() and np.isfinite(pred).all() and np.isfinite(base).all()
    if r['task']=='classification':
        classes=len(r['labels']); assert classes>=2
        assert set(np.unique(y))==set(range(classes))
        assert np.issubdtype(pred.dtype,np.integer) and np.isin(pred,np.arange(classes)).all()
        assert prob.shape==(len(y),classes)
        assert np.isfinite(prob).all() and ((prob>=-1e-7)&(prob<=1+1e-7)).all()
        assert np.allclose(prob.sum(1),1,atol=1e-5)
        assert np.array_equal(prob.argmax(1),pred)
    else:
        assert prob.shape==(len(y),0)
    actual=scores(y,pred,prob if prob.size else None,r['task'])
    baseline=scores(y,base,None,r['task'])
    for key,v in actual.items(): assert v==pytest.approx(r['metrics'][key],rel=1e-7,abs=1e-7)
    for key,v in baseline.items(): assert v==pytest.approx(r['baseline'][key],rel=1e-7,abs=1e-7)


def load_joblib_model(folder):
    import joblib
    f=folder/'model.joblib'
    if f.is_file(): return joblib.load(f)
    m=json.loads((folder/'model_parts.json').read_text(encoding='utf-8'))
    assert m['parts'] and len(m['parts'])==len(set(m['parts']))
    with tempfile.TemporaryFile() as combined:
        digest=hashlib.sha256()
        for name in m['parts']:
            assert re.fullmatch(r'model\.part\d{3}',name)
            data=(folder/name).read_bytes(); combined.write(data); digest.update(data)
        assert combined.tell()==m['size'] and digest.hexdigest()==m['sha256']
        combined.seek(0)
        return joblib.load(combined)


def check_inference(folder,key,r,d,expected_classes=None):
    """Повторный инференс из сохранённых весов; веса не дублируются в GitHub."""
    # Для опубликованной работы используется именно тот экземпляр весов, который приложен к ней.
    p=Path(folder)/'inference'
    if not p.is_dir():
        env=os.environ.get('ML_ARTIFACT_ROOT')
        project=next((x for x in Path(folder).resolve().parents if (x/'ml_utils.py').exists()),None)
        p=Path(env)/key if env else ((project/'.artifacts'/key) if project else p)
    assert p.is_dir(), f'Нет сохранённой модели: {p}'
    if r['kind']=='sklearn':
        import joblib
        model=load_joblib_model(p); x=joblib.load(p/'inputs.joblib')
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        actual=model.steps[-1][1] if isinstance(model,Pipeline) else model
        expected={'01_linear_regression':LinearRegression,'02_logistic_regression':LogisticRegression,'03_decision_tree':DecisionTreeClassifier,'04_random_forest':RandomForestClassifier}[key]
        assert isinstance(actual,expected)
        if key=='03_decision_tree': assert actual.get_depth()<=6 and actual.min_samples_leaf==30
        if key=='04_random_forest': assert len(actual.estimators_)==150 and actual.max_depth==20
        if key=='02_logistic_regression': assert actual.max_iter==1000 and actual.class_weight=='balanced'
        pred=model.predict(x); prob=model.predict_proba(x) if r['task']=='classification' else None
    elif r['kind']=='torch':
        import torch
        # Чтение через Python сохраняет совместимость с Unicode-путями Windows.
        with (p/'model.pt').open('rb') as stream:
            model=torch.jit.load(stream,map_location='cpu').eval()
        x=torch.from_numpy(np.load(p/'inputs.npy',allow_pickle=False))
        layer_types=[getattr(m,'original_name','') for m in model.modules()]
        if key=='01_fcn_bank_marketing':
            import joblib
            prep=joblib.load(p/'preprocess.joblib'); raw=joblib.load(p/'raw_inputs.joblib')
            assert np.allclose(prep.transform(raw).astype('float32'),x.numpy(),atol=1e-6)
            assert x.ndim==2 and layer_types.count('Linear')==3 and 'Conv2d' not in layer_types
        elif key=='02_cnn_fashion_mnist':
            assert tuple(x.shape[1:])==(1,28,28) and layer_types.count('Conv2d')==2
        elif key=='03_rnn_jena_climate':
            assert tuple(x.shape[1:])==(24,1) and 'RNN' in layer_types
        else: raise AssertionError(key)
        with torch.inference_mode(): out=model(x)
        if r['task']=='classification':
            prob=out.softmax(1).numpy(); pred=prob.argmax(1)
        else:
            prob=None; pred=out.numpy()*r['extra']['sigma']+r['extra']['mu']
    elif r['kind']=='transformer':
        import torch
        from transformers import AutoModelForSequenceClassification
        model=AutoModelForSequenceClassification.from_pretrained(p/'model',local_files_only=True,use_safetensors=True).eval()
        assert model.config.model_type=='bert' and model.config.num_hidden_layers==2 and model.config.hidden_size==128 and model.config.num_labels==4
        assert (p/'model'/'tokenizer_config.json').is_file()
        digest=hashlib.sha256(model.state_dict()['bert.encoder.layer.0.attention.self.query.weight'].detach().cpu().numpy().tobytes()).hexdigest()
        assert digest==r['extra']['final_encoder_sha256'] and digest!=r['extra']['initial_encoder_sha256']
        with np.load(p/'inputs.npz',allow_pickle=False) as z: x={k:torch.as_tensor(z[k],dtype=torch.long) for k in z.files}
        with torch.inference_mode(): prob=model(**x).logits.softmax(1).numpy()
        pred=prob.argmax(1)
    else: raise AssertionError(r['kind'])
    n=len(pred); assert n==min(32,len(d['pred']))
    if r['task']=='classification':
        assert prob.shape==(n,expected_classes or len(r['labels']))
        assert np.allclose(prob,d['prob'][:n],atol=2e-4,rtol=2e-3)
        # Equal or numerically indistinguishable maxima can swap class on CPU/GPU.
        changed=np.flatnonzero(pred!=d['pred'][:n]); assert all(abs(prob[i,pred[i]]-prob[i,d['pred'][i]])<2e-4 for i in changed)
    else: assert np.allclose(pred,d['pred'][:n],atol=2e-3,rtol=2e-3)


def check_prediction_csv(folder,r,d):
    import pandas as pd
    t=pd.read_csv(Path(folder)/'test_predictions.csv',dtype={'test_id':str})
    assert list(t.columns)==['test_id','actual','predicted','baseline']+[f'probability_{i}' for i in range(d['prob'].shape[1])]
    assert len(t)==r['test']
    assert t.test_id.tolist()==d['test_ids'].astype(str).tolist()
    for col,key in [('actual','y'),('predicted','pred'),('baseline','baseline')]:
        assert np.allclose(t[col].to_numpy(),d[key],atol=1e-6,rtol=1e-6)
    if d['prob'].size:
        assert np.allclose(t.iloc[:,4:].to_numpy(),d['prob'],atol=1e-6,rtol=1e-6)


def check_notebook_graphs(folder,expected):
    import nbformat
    from PIL import Image
    folder=Path(folder); files=list(folder.glob('*.ipynb')); assert len(files)==1
    n=nbformat.read(files[0],as_version=4); nbformat.validate(n)
    manifest=json.loads((folder/'graphs.json').read_text(encoding='utf-8'))
    blocks=[(i,c) for i,c in enumerate(n.cells) if c.cell_type=='code' and 'plt.show()' in c.source]
    assert len(blocks)==expected>=10
    found=[]
    for i,c in enumerate(n.cells):
        if c.cell_type!='code': continue
        assert not any(o.get('output_type')=='error' for o in c.get('outputs',[]))
        if 'skip-build' not in c.metadata.get('tags',[]): assert c.execution_count is not None, f'Не выполнена ячейка {i+1}'
    for block,(i,c) in enumerate(blocks,1):
        assert n.cells[i+1].cell_type=='markdown' and n.cells[i+1].source.strip()
        pngs=[o['data']['image/png'] for o in c.outputs if 'image/png' in o.get('data',{})]
        gs=[g for g in manifest if g['block']==block]
        assert len(pngs)==len(gs)>0
        for encoded,g in zip(pngs,gs):
            data=base64.b64decode(encoded,validate=True)
            with Image.open(io.BytesIO(data)) as im: im.verify()
            f=folder/g['file']; assert f.read_bytes()==data
            assert g['description']==n.cells[i+1].source and g['observation'].strip()
            assert hashlib.sha256(data).hexdigest()==g['sha256']
            found.append(f.resolve())
    assert sorted(found)==sorted(p.resolve() for p in (folder/'figures').glob('*.png'))
