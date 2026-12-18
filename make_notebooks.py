import json
from pathlib import Path
texts=[
"OpenCV. HSV-маска выделяет красный объект. Центроид вычисляется по моментам контура. На следующих кадрах отображается история координат. Видео синтетическое.",
"PyTorch. Сверточная сеть классифицирует MNIST и FashionMNIST. Требования: MNIST ≥95% за 5 эпох и менее 15000 параметров, FashionMNIST ≥88.5%.",
"Классификация Симпсонов. ResNet18 с предобученными весами адаптируется к классам обучающей выборки. Для Kaggle нужны официальные данные и отправка CSV.",
"Детекция YOLOv8. Обучение использует YAML датасета в формате Ultralytics. Оцениваются mAP50 и порог F1. Требуются реальные данные и обучение.",
"Трекинг. Сравнение центров, памяти, прогноза скорости и восстановления по признакам. Демонстрация использует синтетические рамки и признаки."
]
commands=[
"%run generate.py\n%run track.py source.mp4 --out result.mp4",
"%run train.py mnist",
"# Укажите пути к распакованным данным Kaggle\n# %run train.py --train data/train --test data/test",
"# Укажите YAML датасета\n# %run train.py --data data.yaml",
"%run demo.py"
]
for i,(desc,code) in enumerate(zip(texts,commands),1):
    cells=[{'cell_type':'markdown','metadata':{},'source':[desc]}, {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code.splitlines(True)}]
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells}
    for j,c in enumerate(cells): c['id']=f'cell-{j}'
    Path(f'PR{i}/PR{i}.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf8')
