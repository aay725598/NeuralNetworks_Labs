# Лабораторные работы 1–6 по курсу «Нейронные сети»

**Студент:** Вэнь Юаньгуан  
**Группа:** 8ВМ53  
**Университет:** Томский политехнический университет

В репозитории собраны материалы шести лабораторных работ:

1. t-SNE и PCA для визуализации признаков лица.
2. Классификация и регрессия по геометрическим признакам лица.
3. Классификация и регрессия по признакам OpenSMILE.
4. Регрессия valence/arousal по изображениям лица (2D-CNN).
5. Регрессия valence/arousal по видео (3D-CNN).
6. Регрессия valence/arousal по Mel-спектрограммам (STPNet).

## Структура репозитория

- `code/NeuralNetworks/` — основной Python-код, основанный на учебном проекте курса и доработанный для шести заданий.
- `labs/01_data_visualization/` — код и скрипты запуска задачи 1.
- `labs/02_video_feature_classification/` — скрипты задачи 2.
- `labs/03_audio_feature_classification/` — скрипты задачи 3.
- `labs/04_VEmotionNet/` — конфигурация и скрипты оценки задачи 4.
- `labs/05_VEmotionNet_3D/` — конфигурация, оценка и step-эксперименты задачи 5.
- `labs/06_AEmotionNet/` — конфигурация, оценка и pooling-эксперименты задачи 6.
- `reports/task1/`–`reports/task6/` — итоговые PDF-отчёты и исходники LaTeX с рисунками и обложкой.

## Важно

- Большие файлы данных, чекпоинты, логи и виртуальное окружение в репозиторий не включены.
- Для запуска нужны наборы RAVDESS, OMGEmotionChallenge и AFEW-VA в каталоге `data/`, а также OpenSMILE 2.3.0.
- Пути к данным в конфигурациях были локальными; при запуске на другом компьютере их нужно заменить.
- OpenSMILE используется как внешняя программа, а не как Python-пакет.
- Основной Python-код находится в `code/NeuralNetworks/`; в `labs/` лежат конфигурации и вспомогательные скрипты.

## Основные файлы кода

| Задание | Код |
|---|---|
| 1 | `code/NeuralNetworks/data_visualization/dataviz.py`, `t_sne/tsne.py`, `t_sne/wrapper.py` |
| 2 | `code/NeuralNetworks/video_feature_classification/main.py`, `accuracy.py`, `regression.py` |
| 3 | `code/NeuralNetworks/audio_feature_classification/main.py`, `voice_feature_extraction.py`, `accuracy.py` |
| 4 | `code/NeuralNetworks/pytorch/VEmotionNet/main.py`, `models/pretrained_net.py`, `common/losses.py` |
| 5 | `code/NeuralNetworks/pytorch/VEmotionNet/main.py`, `models/pretrained_net.py`, `accuracy.py` |
| 6 | `code/NeuralNetworks/pytorch/AEmotionNet/main.py`, `models/stp_net.py`, `common/audio_processor.py` |

## Запуск

```bat
pip install -r requirements.txt
```

Далее активируйте своё окружение Python и запускайте нужный `run.bat` из папки соответствующей лабораторной работы. Для задач 4–6 также предусмотрены `test.bat` и `demo.bat`.
