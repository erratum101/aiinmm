# ПР3. Классификация Симпсонов

ResNet18 с весами ImageNet дообучена на 3 879 изображениях 42 классов. Валидация содержит 685 изображений. Лучшая macro F1 на локальной валидации равна 0,9094. История всех 20 эпох сохранена в history.json.

Источник — публичный датасет https://www.kaggle.com/datasets/alexattia/the-simpsons-characters-dataset . Для экономии трафика download_subset.py извлекает блоки до 160 изображений на класс. Разделение случайное внутри блока. Соседние кадры могут быть похожи, поэтому локальная оценка может быть завышена. Конкурсный F1 неизвестен.

## Воспроизведение

Из PR3 установите зависимости torch, torchvision, requests, scikit-learn и pandas. Запустите python download_subset.py. Затем скачайте https://download.pytorch.org/models/resnet18-f37072fd.pth в data/ и запустите python train_validated.py --epochs 20.

best.pt содержит лучшую модель. Для конкурсного теста подготовьте изображения и sample_submission.csv, затем запустите

python predict.py --images путь_к_test --sample sample_submission.csv

Отправьте submission.csv в конкурс. Для сдачи нужны фактический Kaggle F1, скриншот профиля и защита. Конкурсный тест и отправка пока отсутствуют.
