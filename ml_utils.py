"""Общие операции загрузки, разбиения и сохранения результатов."""
import os, io, json, ssl, hashlib, urllib.request, zipfile, gzip, struct, re
from pathlib import Path
import numpy as np
import pandas as pd
import certifi
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, mean_absolute_error, mean_squared_error, r2_score)

ROOT = Path(os.environ.get('ML_PROJECT_ROOT', Path(__file__).resolve().parent))
CACHE = Path(os.environ.get('ML_DATA_CACHE', ROOT / 'data_cache'))
ART = Path(os.environ.get('ML_ARTIFACT_ROOT', ROOT / '.artifacts'))
CACHE.mkdir(parents=True, exist_ok=True)
SOURCE_FILES={}

def register_source(path):
    path=Path(path).resolve()
    SOURCE_FILES[path.name]={'bytes':path.stat().st_size,'sha256':sha256_file(path)}
    return path



def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def fetch(name, urls, md5=None, sha256=None):
    """HTTPS с проверкой сертификатов; файл из кэша используется повторно."""
    path = CACHE / name
    def valid(p):
        if not p.is_file() or p.stat().st_size == 0: return False
        if md5 or sha256:
            h = hashlib.sha256() if sha256 else hashlib.md5()
            with p.open('rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
            if h.hexdigest() != (sha256 or md5): return False
        if name.endswith('.zip') and not zipfile.is_zipfile(p): return False
        return True
    if valid(path): return register_source(path)
    errors = []
    tmp = path.with_suffix(path.suffix+'.part')
    for url in urls:
        for context in (ssl.create_default_context(cafile=certifi.where()), ssl.create_default_context()):
            try:
                req = urllib.request.Request(url, headers={'User-Agent':'Python ML course'})
                with urllib.request.urlopen(req, context=context, timeout=90) as r, tmp.open('wb') as f:
                    import shutil
                    shutil.copyfileobj(r, f)
                if not valid(tmp): raise ValueError('Некорректный архив или контрольная сумма')
                if name.endswith('.zip'):
                    with zipfile.ZipFile(tmp) as z:
                        bad=z.testzip()
                        if bad: raise ValueError(f'Повреждён файл внутри ZIP: {bad}')
                tmp.replace(path)
                return register_source(path)
            except Exception as e:
                errors.append(f'{url}: {e}')
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f'Не удалось скачать {name}. Скачайте оригинал вручную в {CACHE}.\n'+'\n'.join(errors))


def read_zip_table(path, suffix, **kwargs):
    """Таблица читается потоком из ZIP; большой TXT не распаковывается в RAM целиком."""
    def locate(archive):
        with zipfile.ZipFile(archive) as z:
            names=[n for n in z.namelist() if not n.startswith('__MACOSX/') and not n.endswith('/')]
            exact=[n for n in names if n.lower().endswith(suffix.lower())]
            if exact:
                with z.open(exact[0]) as data:
                    return pd.read_excel(data, **kwargs) if suffix.lower().endswith('.xlsx') else pd.read_csv(data, **kwargs)
            for n in names:
                if n.lower().endswith('.zip'):
                    nested=locate(io.BytesIO(z.read(n)))
                    if nested is not None: return nested
        return None
    result=locate(path)
    if result is None: raise ValueError(f'В архиве отсутствует {suffix}')
    return result


def bank_marketing():
    direct = CACHE / 'bank-full.csv'
    if direct.exists() and sha256_file(direct)=='d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d': df=pd.read_csv(register_source(direct),sep=';')
    else:
        try:
            p=fetch('bank_marketing.zip',['https://archive.ics.uci.edu/static/public/222/bank+marketing.zip','https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip'])
            with zipfile.ZipFile(p) as z:
                names=z.namelist(); n=next((x for x in names if x.endswith('bank-full.csv')),None)
                if n: df=pd.read_csv(z.open(n),sep=';')
                else:
                    n=next(x for x in names if x.split('/')[-1]=='bank.zip')
                    with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
                        df=pd.read_csv(inner.open(next(x for x in inner.namelist() if x.endswith('bank-full.csv'))),sep=';')
        except Exception:
            # Резервный файл того же набора; схема и число строк проверяются ниже.
            p=fetch('bank-full.csv',['https://raw.githubusercontent.com/raederhans/ca6003-bank-marketing/main/data/raw/bank-full.csv','https://raw.githubusercontent.com/chuvanan/bank-marketing-data/master/bank-full.csv','https://raw.githubusercontent.com/Andarisa/Bank-Marketing-Analysis/master/bank-full.csv'],sha256='d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d')
            df=pd.read_csv(p,sep=';')
    if len(df)!=45211 or not {'age','job','y','duration','balance'}.issubset(df.columns) or set(df.y)!= {'yes','no'}:
        raise ValueError('Ожидается оригинальный bank-full.csv: 45211 строк, разделитель ; и столбец y.')
    return df


def fashion_data():
    base='https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
    files=[('train-images-idx3-ubyte.gz','8d4fb7e6c68d591d4c3dfef9ec88bf0d'),('train-labels-idx1-ubyte.gz','25c81989df183df01b3e8a0aad5dffbe'),('t10k-images-idx3-ubyte.gz','bef4ecab320f06d8554ea6380940ec79'),('t10k-labels-idx1-ubyte.gz','bb300cfdad3c16e7a12a480ee83cd310')]
    result=[]
    for n,md5 in files:
        p=fetch(n,[base+n],md5)
        with gzip.open(p,'rb') as f:
            magic, count=struct.unpack('>II',f.read(8))
            if magic==2051:
                h,w=struct.unpack('>II',f.read(8)); x=np.frombuffer(f.read(),dtype=np.uint8).reshape(count,h,w)
            elif magic==2049: x=np.frombuffer(f.read(),dtype=np.uint8); assert len(x)==count
            else: raise ValueError('Неверный формат IDX')
        result.append(x)
    assert [len(x) for x in result]==[60000,60000,10000,10000]
    return result


def scores(y,pred,prob=None,task='classification'):
    if task=='regression':
        return {'MAE':float(mean_absolute_error(y,pred)), 'RMSE':float(np.sqrt(mean_squared_error(y,pred))), 'R2':float(r2_score(y,pred))}
    d={'Accuracy':float(accuracy_score(y,pred)), 'Macro Precision':float(precision_score(y,pred,average='macro',zero_division=0)), 'Macro Recall':float(recall_score(y,pred,average='macro',zero_division=0)), 'Macro F1':float(f1_score(y,pred,average='macro',zero_division=0))}
    if prob is not None and np.asarray(prob).ndim==2 and np.asarray(prob).shape[1]==2:
        d.update({'ROC-AUC':float(roc_auc_score(y,prob[:,1])), 'PR-AUC (AP)':float(average_precision_score(y,prob[:,1]))})
    return d


def save_evaluation(key, *, y, pred, prob=None, train_ids, test_ids, val_ids=(), raw_count, real_train, fit_count, task, baseline, model, inputs, kind, parents=None, labels=(), extra=None, split_groups=None, preprocess=None, raw_inputs=None):
    """Сохраняются результаты независимого теста и небольшой набор для повторного инференса."""
    import joblib
    p=ART/key; p.mkdir(parents=True,exist_ok=True)
    y=np.asarray(y); pred=np.asarray(pred); prob=np.asarray(prob) if prob is not None else np.empty((len(y),0))
    train_ids=np.asarray(train_ids); test_ids=np.asarray(test_ids); val_ids=np.asarray(val_ids)
    verify_volume(real_train)
    if int(fit_count)!=int(real_train) or parents is not None: raise ValueError('Допускаются только исходные записи, без расширения Train.')
    if int((extra or {}).get('cleaned',0))<30000 or raw_count<30000: raise ValueError('Недостаточный объём исходных данных после очистки.')
    par=np.empty((0,2),dtype=int)
    groups={}
    if split_groups is not None:
        for k,g in zip(('train','val','test'),split_groups): groups[k+'_groups']=np.asarray(g,dtype=str)
        group_sets=[set(g.tolist()) for g in groups.values()]
        if any(group_sets[i]&group_sets[j] for i in range(3) for j in range(i+1,3)): raise ValueError('Пересечение групп выборок')
    report={'key':key,'task':task,'kind':kind,'raw_count':int(raw_count),'real_train':int(real_train),'fit_count':int(fit_count),'validation':len(val_ids),'test':len(y),'synthetic':int(fit_count-real_train),'metrics':scores(y,pred,prob if prob.size else None,task),'baseline':scores(y,baseline,None,task),'labels':list(map(str,labels)), 'extra':extra or {}, 'sources':dict(SOURCE_FILES)}
    np.savez_compressed(p/'evaluation.npz',y=y,pred=pred,prob=prob,baseline=baseline,train_ids=train_ids,test_ids=test_ids,val_ids=val_ids,parents=par,**groups)
    # Первые 32 независимых тестовых объекта для повторной проверки модели.
    if kind=='sklearn':
        joblib.dump(model,p/'model.joblib',compress=3); joblib.dump(inputs.iloc[:32] if isinstance(inputs,pd.DataFrame) else inputs[:32],p/'inputs.joblib',compress=3)
    elif kind=='torch':
        import torch
        model=model.cpu().eval(); x=torch.as_tensor(inputs[:32],dtype=torch.float32)
        traced=torch.jit.trace(model,x)
        # Python открывает Unicode-путь; TorchScript работает с файловым объектом.
        target=p/'model.pt'; temporary=p/'model.pt.part'
        try:
            with temporary.open('wb') as stream:
                torch.jit.save(traced,stream)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        np.save(p/'inputs.npy',x.numpy())
    elif kind=='transformer':
        model.cpu().eval().save_pretrained(p/'model',safe_serialization=True)
        np.savez_compressed(p/'inputs.npz',**{k:np.asarray(v)[:32] for k,v in inputs.items()})
    else: raise ValueError(kind)
    if preprocess is not None:
        if raw_inputs is None: raise ValueError('Для проверки преобразования нужны исходные входы.')
        joblib.dump(preprocess,p/'preprocess.joblib',compress=3)
        joblib.dump(raw_inputs.iloc[:32],p/'raw_inputs.joblib',compress=3)
    (p/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Исходные записи:',raw_count,'; Train (реальные):',real_train,'; Train (всего):',fit_count,'; Test:',len(y))
    print(pd.Series(report['metrics']).to_string())
    print('Базовый прогноз:'); print(pd.Series(report['baseline']).to_string())
    return report


def fit_network(model, X_train, y_train, X_val, y_val, *, epochs, batch_size, lr, task='classification', class_weights=None):
    """Пакетное обучение; выбираются веса с наименьшей ошибкой Validation."""
    import torch, copy
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=model.to(device)
    dtype=torch.long if task=='classification' else torch.float32
    def loader(x,y,shuffle):
        return DataLoader(TensorDataset(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(y,dtype=dtype)),batch_size=batch_size,shuffle=shuffle,generator=torch.Generator().manual_seed(42) if shuffle else None)
    train,valid=loader(X_train,y_train,True),loader(X_val,y_val,False)
    weights=torch.as_tensor(class_weights,dtype=torch.float32,device=device) if class_weights is not None else None
    loss_fn=nn.CrossEntropyLoss(weight=weights) if task=='classification' else nn.MSELoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    history=[]; best=float('inf'); state=None
    for epoch in range(epochs):
        row={'epoch':epoch+1}
        for name, batches in [('train',train),('val',valid)]:
            training=name=='train'; model.train(training); total=0.; denominator=0.; correct=0; count=0
            with torch.set_grad_enabled(training):
                for x,y in batches:
                    x,y=x.to(device),y.to(device)
                    if training: optimizer.zero_grad()
                    out=model(x); loss=loss_fn(out,y)
                    if training:
                        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
                    batch_weight=float(weights[y].sum().item()) if task=='classification' and weights is not None else len(y)
                    total+=loss.item()*batch_weight; denominator+=batch_weight; count+=len(y)
                    if task=='classification': correct+=(out.argmax(1)==y).sum().item()
            row[name+'_loss']=total/denominator
            if task=='classification': row[name+'_accuracy']=correct/count
        history.append(row); print(row)
        if row['val_loss']<best:
            best=row['val_loss']; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model,pd.DataFrame(history),device


def predict_network(model,x,device,task='classification',batch=512):
    import torch
    out=[]
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(x),batch):
            v=model(torch.as_tensor(x[start:start+batch],dtype=torch.float32,device=device))
            out.append((v.softmax(1) if task=='classification' else v).cpu().numpy())
    a=np.concatenate(out)
    return (a.argmax(1),a) if task=='classification' else (a,None)


def unique_images(x,y,excluded=()):
    """Исключаются повторы и все изображения с противоречивой разметкой."""
    blocked=set(excluded); first={}; conflicts=set(); keys=[]
    for i,im in enumerate(x):
        h=hashlib.sha256(im.tobytes()).hexdigest(); keys.append(h)
        if h in first and y[first[h]]!=y[i]: conflicts.add(h)
        else: first.setdefault(h,i)
    keep=[i for h,i in first.items() if h not in blocked and h not in conflicts]
    hashes=np.asarray([keys[i] for i in keep],dtype=str)
    print('Исключено изображений:',len(x)-len(keep),'конфликтующих хэшей:',len(conflicts))
    return x[keep],y[keep],hashes


def verify_volume(n,minimum=30000):
    if n<minimum: raise ValueError(f'В Train только {n} записей, необходимо не менее {minimum}.')


def rice_msc():
    """Исходные морфологические, геометрические и цветовые измерения Rice MSC."""
    from scipy.io import arff
    def read_table(path_or_stream, name):
        if name.lower().endswith('.arff'):
            if hasattr(path_or_stream,'read'):
                source=io.StringIO(path_or_stream.read().decode('utf-8-sig'))
            else: source=str(path_or_stream)
            return pd.DataFrame(arff.loadarff(source)[0])
        if name.lower().endswith('.xlsx'): return pd.read_excel(path_or_stream)
        return pd.read_csv(path_or_stream,low_memory=False)
    files=[p for p in CACHE.iterdir() if p.is_file() and 'rice' in p.name.lower() and 'msc' in p.name.lower() and p.suffix.lower() in ('.arff','.xlsx','.csv')]
    if files:
        f=sorted(files,key=lambda p: {'.arff':0,'.csv':1,'.xlsx':2}[p.suffix.lower()])[0]; df=read_table(register_source(f),f.name)
    else:
        p=fetch('rice_msc.zip',['https://www.muratkoklu.com/datasets/vtdhnd08.php','https://muratkoklu.com/datasets/vtdhnd08.php','https://www.kaggle.com/api/v1/datasets/download/muratkokludataset/rice-msc-dataset'])
        with zipfile.ZipFile(p) as z:
            names=[n for n in z.namelist() if not n.startswith('__MACOSX/') and 'rice' in n.lower() and 'msc' in n.lower() and n.lower().endswith(('.arff','.csv','.xlsx'))]
            if not names: raise ValueError('В архиве отсутствует таблица Rice MSC; извлеките оригинальный ARFF/XLSX в data_cache.')
            n=sorted(names,key=lambda n:0 if n.lower().endswith('.arff') else 1 if n.lower().endswith('.csv') else 2)[0]
            df=read_table(io.BytesIO(z.read(n)),n)
    df.columns=[re.sub(r'[^A-Z0-9]+','_',str(c).strip().upper()).strip('_') for c in df.columns]
    aliases={'MAJORAXIS':'MAJOR_AXIS','MAJORAXISLENGTH':'MAJOR_AXIS','MAJOR_AXIS_LENGTH':'MAJOR_AXIS','MINORAXIS':'MINOR_AXIS','MINORAXISLENGTH':'MINOR_AXIS','MINOR_AXIS_LENGTH':'MINOR_AXIS','CLASS_NAME':'CLASS'}
    df=df.rename(columns=aliases)
    if df.columns.duplicated().any(): raise ValueError('Повторяющиеся названия признаков Rice MSC.')
    if 'CLASS' not in df or len(df)!=75000: raise ValueError('Ожидается исходная таблица Rice MSC: 75 000 строк и CLASS.')
    df['CLASS']=df['CLASS'].map(lambda x:x.decode('utf-8') if isinstance(x,bytes) else str(x).strip())
    return df


def bert_tiny_files():
    """Загрузка зафиксированной версии предобученных весов по HTTPS."""
    import shutil
    revision='30b0a37ccaaa32f332884b96992754e246e48c5f'
    base='https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/'+revision+'/'
    folder=CACHE/'bert_tiny_pretrained'; folder.mkdir(exist_ok=True)
    files={'config.json':None,'vocab.txt':None,'model.safetensors':'7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414'}
    for name,digest in files.items():
        source=fetch('bert_tiny_'+name,[base+name],sha256=digest)
        shutil.copy2(source,folder/name)
    config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    assert config['model_type']=='bert' and config['num_hidden_layers']==2 and config['hidden_size']==128
    return folder


def correlation_observation(frame):
    corr=frame.corr(numeric_only=True)
    if len(corr)<2: return 'Недостаточно числовых признаков для парной корреляции.'
    pairs=corr.where(np.triu(np.ones(corr.shape,dtype=bool),k=1)).stack()
    if pairs.empty: return 'Корреляции не определены для постоянных признаков.'
    a,b=pairs.abs().idxmax()
    return f'Наибольшая по модулю парная корреляция: {a} и {b}, r={pairs.loc[(a,b)]:.3f}.'


def class_observation(y, labels):
    counts=np.bincount(np.asarray(y,dtype=int),minlength=len(labels))
    return '; '.join(f'{name}: {n} ({n/counts.sum():.1%})' for name,n in zip(labels,counts))+'.'


def numeric_observation(values, name):
    a=np.asarray(values,dtype=float).ravel(); a=a[np.isfinite(a)]
    if len(a)==0: return f'{name}: нет конечных значений.'
    q=np.quantile(a,[0,.25,.5,.75,1])
    return f'{name}: минимум {q[0]:.5g}, Q1 {q[1]:.5g}, медиана {q[2]:.5g}, Q3 {q[3]:.5g}, максимум {q[4]:.5g}.'
