# Источники данных и предобученных весов

Все модели используют отдельные исходные наборы. Размер исходного набора приведён по документации владельца. Точные значения после очистки и разделения выводятся при выполнении ноутбуков. Искусственное создание записей и увеличение объёма за счёт повторения строк не используются.

| Модель | Источник | Объём и назначение | Файл кэша |
|---|---|---|---|
| Линейная регрессия | [FuelEconomy.gov — Download Fuel Economy Data](https://www.fueleconomy.gov/feg/download.shtml), [поля данных](https://www.fueleconomy.gov/feg/ws/) | Десятки тысяч конфигураций с 1984 года; прогноз комбинированного MPG. Электрические MPGe исключаются. | `vehicles.csv.zip` |
| Логистическая регрессия | [Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL (Website), UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset), [статья](https://doi.org/10.1016/j.cose.2023.103545) | 235 795 адресов сайтов: 134 850 легитимных, 100 945 фишинговых. CC BY 4.0. Адреса анализируются как строки и не открываются. | `phiusiil.zip` |
| Дерево решений | [Crop mapping using fused optical-radar data set, UCI (2020)](https://archive.ics.uci.edu/dataset/525/crop+mapping+using+fused+optical+radar+data+set), [DOI](https://doi.org/10.24432/C5G89D) | 325 834 записи измерений двух дат 2012 года; 7 исходных культур, целевой класс — рапс (3) против остальных. CC BY 4.0. | `winnipeg_crop.zip` |
| Случайный лес | [Rice MSC Dataset, Murat Koklu](https://www.muratkoklu.com/datasets/), [публикация Koklu, Cinar & Taspinar (2021)](https://doi.org/10.1016/j.compag.2021.106285), [идентификация сортов](https://doi.org/10.15832/ankutbd.862482), [зеркало автора Kaggle](https://www.kaggle.com/datasets/muratkokludataset/rice-msc-dataset) | 75 000 измерений по изображениям пяти сортов риса, 106 признаков. В работе выбраны морфологические и геометрические признаки. | `rice_msc.zip` либо `Rice_MSC_Dataset.arff` / `.xlsx` / `.csv` |
| FCN | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | 45 211 исходных записей о клиентах; классификация отклика. | `bank_marketing.zip` |
| CNN | [Fashion-MNIST, Zalando Research](https://github.com/zalandoresearch/fashion-mnist) | 60 000 официальных Train, 10 000 Test; 10 классов одежды. | четыре исходных файла IDX `.gz` |
| RNN | [Jena Climate, Max Planck Institute / TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/time_series) | Около 420 000 десятиминутных измерений. Из реальных часовых средних формируются окна по 24 часа. | `jena_climate_2009_2016.csv.zip` |
| Transformer | [Gasparetti, F. (2017). News Aggregator, UCI](https://archive.ics.uci.edu/dataset/359/news+aggregator), [DOI](https://doi.org/10.24432/C5F61C) | 422 937 страниц новостных сайтов; 4 категории, для модели используются заголовки. CC BY 4.0. | `news_aggregator.zip` |
| Предобученные веса | [Google BERT-Tiny (L=2, H=128, A=2)](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) | Apache-2.0; дообучаются все параметры. | кэш Hugging Face |

## Особенности разбиения

- EPA: группы «модельный год, марка, модель» не пересекаются.
- PhiUSIIL: точные домены после нормализации не пересекаются между Train и Test. Разные поддомены одной организации могут оставаться в разных разделах.
- Bank Marketing: разбиение по совпадающим входным признакам без duration; группы не пересекаются.
- Crop Mapping: пространственно связанные записи одного региона; без координат отдельных полей не проверяется переносимость на новые поля.
- Rice MSC: проверяется отсутствие точных дубликатов по выбранным признакам; переносимость на другие условия съёмки не проверяется.
- RNN: исходные измерения реальны, но соседние временные окна внутри одного раздела перекрываются. Между разделами окна не пересекаются по часам.
- News Aggregator: сюжеты не пересекаются между выборками, точные повторы заголовков исключаются; 30 000 Train, 5 000 Validation, 7 600 Test отбираются из раздельных пулов.

Перед сдачей необходимо сверить выбор датасетов с перечнем работ других студентов. Открытый доступ не означает, что набор гарантированно никто из них не использовал. Если требуется ручная загрузка, оригинальные файлы сохраняются локально в `data_cache`; исходные данные в репозиторий не копируются.

Для BERT фиксируется ревизия `30b0a37ccaaa32f332884b96992754e246e48c5f`. SHA-256 `model.safetensors`: `7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414`. При ручной загрузке с [этой ревизии](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f) поместить файлы в `data_cache` под именами `bert_tiny_config.json`, `bert_tiny_vocab.txt`, `bert_tiny_model.safetensors`.
