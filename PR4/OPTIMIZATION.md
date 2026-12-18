# Подбор confidence и оптимизация ПР4

Подбор выполнен на val при imgsz=640 и IoU=0.5. Лучший F1=0.9636 при confidence=0.45. TP=53, FP=2, FN=2. Полная таблица в benchmark_tnf/confidence.csv.

ONNX сохранён в runs/the_north_face/weights/best.onnx. Замеры на тестовых 7 кадрах при imgsz=640 записаны в benchmark_tnf/benchmark.csv. Это отдельный эксперимент от оценки при imgsz=960. Latency включает вызов predict с подготовкой и постобработкой, усреднён по 30 вызовам после 5 прогревочных.

TensorRT 10.16.1.11 установлен в .venv_opt. Engine построен из байтов ONNX для обхода ошибки кодировки кириллического пути. FP16, 640×640. Замеры всех четырёх вариантов находятся в benchmark_tnf/benchmark.csv.

## Повторить на Windows с NVIDIA

Из корня проекта в PowerShell

    python PR4/optimize_tnf.py confidence
    python -m venv --system-site-packages PR4/.venv_opt
    PR4/.venv_opt/Scripts/python.exe -m pip install "protobuf>=6.31,<7" onnxslim
    PR4/.venv_opt/Scripts/python.exe -m pip install --extra-index-url https://pypi.nvidia.com "tensorrt-cu12==10.16.1.11"
    PR4/.venv_opt/Scripts/python.exe PR4/optimize_tnf.py export
    PR4/.venv_opt/Scripts/python.exe PR4/optimize_tnf.py bench

TensorRT требует совместимого драйвера и GPU. Установка библиотек занимает несколько гигабайт. Если загрузка повреждена, повторите pip с --no-cache-dir --timeout 120. Не отключайте проверку контрольной суммы. Engine строится на целевой GPU и может требовать пересборки на другом компьютере.

Для веб-камеры с подобранным порогом

    python PR4/webcam.py --conf 0.45
