# IEEE-CIS Fraud Detection — ML R&D

Исследовательский проект по обнаружению мошеннических онлайн-транзакций на данных [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection). Два домашних задания объединены общей задачей и протоколом оценки, но имеют самостоятельные отчёты и результаты.

## Навигация

| Работа | Содержание | Отчёт | Код и результаты |
|---|---|---|---|
| **ДЗ1** | Постановка задачи, EDA, логистическая регрессия, временная валидация | [README_HW1.md](README_HW1.md) | [Ноутбук](IEEE_Fraud_EDA.ipynb) · [Результаты](results/) |
| **ДЗ2** | Два улучшения, 12 запусков, трекинг экспериментов и две абляции | [README_HW2.md — ветка ДЗ2](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/blob/hw2-experiments/README_HW2.md) | [Ноутбук ДЗ2](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/blob/hw2-experiments/IEEE_Fraud_HW2.ipynb) · [Результаты ДЗ2](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/tree/hw2-experiments/results/hw2) |

> ДЗ2 пока находится в отдельной ветке и [PR №1](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/1). После объединения PR ссылки на отчёт, ноутбук и результаты можно сделать относительными (`README_HW2.md`, `IEEE_Fraud_HW2.ipynb`, `results/hw2/`).

## Задача и протокол

Цель — оценить вероятность мошенничества (`isFraud`) для каждой онлайн-транзакции. В ДЗ1 фиксируется исходный baseline: `LogisticRegression` с пятью транзакционными признаками. ДЗ2 использует ту же модель и те же временные фолды, но исследует вклад групп `identity` и `C1/C2`.

Основная метрика — **ROC-AUC**. Дополнительные — **Average Precision**, **Precision@1%** и **Recall@1%**. Для контроля утечек применяются хронологическое разделение и `Pipeline` с обучением преобразований только на train.

## Ключевые результаты

| Эксперимент | ROC-AUC | Average Precision |
|---|---:|---:|
| ДЗ1: baseline, внешний временной holdout | 0,74998 | 0,14182 |
| ДЗ2: контроль A, среднее по 3 внутренним фолдам | 0,74953 | 0,14121 |
| ДЗ2: B (+identity), среднее по 3 фолдам | **0,75252** | 0,17430 |
| ДЗ2: D (+identity + C1/C2), среднее по 3 фолдам | 0,75126 | **0,23791** |

*Результаты внешнего holdout и средние по внутренним фолдам относятся к разным протоколам оценки; их нельзя напрямую трактовать как прирост одной и той же модели. Приросты ДЗ2 сравниваются только между вариантами на одинаковых внутренних фолдах.*

### Основные выводы EDA (ДЗ1)

- В исходной train-части доля мошеннических транзакций — около **3,51%**; обычная accuracy вводит в заблуждение.
- Сведения `identity` есть не у всех транзакций, а ряд признаков содержит значительные пропуски; отсутствие информации требует отдельного анализа.
- Доля мошенничества и качество baseline меняются во времени; это обосновывает хронологическую валидацию.
- Различия по категориям и суммам транзакций носят описательный характер и сами по себе не доказывают причинности.

## Воспроизведение

Исходный ZIP Kaggle не публикуется и должен быть доступен локально согласно инструкциям в [отчёте ДЗ1](README_HW1.md) и [отчёте ДЗ2](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/blob/hw2-experiments/README_HW2.md).

```bash
# ДЗ1: baseline
python -m src.train --config configs/baseline.json
python -m src.evaluate --config configs/baseline.json

# ДЗ2: после получения файлов ветки hw2-experiments
python -m src.hw2_experiments --config configs/hw2_experiments.json
```

## История работ

- **ДЗ1:** исходный коммит [9 ноября 2026](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/commit/9ea13b7198); [завершающее обновление документации 9 ноября](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/commit/f3d51157e6).
- **ДЗ2:** [первоначальный PR №1 от 22 ноября 2026](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/1) и коммит [`8a0cdcb`](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/commit/8a0cdcb5f8463c1f39a2727c1c89f09da1ae098d).
- Последующие изменения навигации и структуры отчётов являются **редакционными** и не меняют результаты первоначальных сдач.

## Источники

- [Данные IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
- [Домашние задания и критерии курса](https://github.com/PikaChuChuMF/RnD-ML-Course-2026-2)
- Подробные методологические источники и сведения о происхождении кода представлены в отдельных README.
