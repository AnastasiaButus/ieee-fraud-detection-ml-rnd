# IEEE-CIS Fraud Detection — ML R&D

Исследовательский проект по обнаружению мошеннических онлайн-транзакций на основе данных [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection). Работа выполнена в рамках курса «Исследования и разработка в ML» и охватывает три последовательных этапа: постановку задачи и baseline, проверку улучшений и абляции, анализ ошибок и устойчивости.

## Навигация по домашним заданиям

| Работа | Содержание | Отчёт | Ноутбук и результаты | Pull Request |
|---|---|---|---|---|
| **ДЗ1** | EDA, baseline, протокол временной валидации | [README_HW1.md](README_HW1.md) | [Ноутбук](IEEE_Fraud_EDA.ipynb) · [Результаты](results/) | [PR №2 — исторический просмотр](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/2) |
| **ДЗ2** | Две группы улучшений, 12 запусков, трекинг и две абляции | [README_HW2.md](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/blob/hw2-experiments/README_HW2.md) | [Ноутбук](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/blob/hw2-experiments/IEEE_Fraud_HW2.ipynb) · [Результаты](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/tree/hw2-experiments/results/hw2) | [PR №1](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/1) |
| **ДЗ3** | Примеры ошибок, диагностика по срезам, две проверки устойчивости | [README_HW3.md](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/blob/hw3-diagnostics/README_HW3.md) | [Ноутбук](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/blob/hw3-diagnostics/IEEE_Fraud_HW3.ipynb) · [Результаты](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/tree/hw3-diagnostics/results/hw3) | [PR №3](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/3) |

> Материалы ДЗ2 и ДЗ3 пока находятся в отдельных ветках и открытых PR. Ссылки выше ведут на соответствующие версии файлов. PR ДЗ1 создан позднее для исторического просмотра и не обозначает дату первоначальной сдачи.

## Задача и протокол оценки

**Задача:** по доступным характеристикам онлайн-транзакции оценить риск мошенничества (`isFraud`, бинарная классификация). Единица наблюдения — отдельная транзакция.

**Основная метрика:** ROC-AUC; дополнительные метрики — Average Precision (AP), Precision@1% и Recall@1%. Используются хронологические разбиения и расширяющиеся обучающие окна (expanding-window). Преобразования признаков обучаются только на train соответствующего разбиения.

В ДЗ1 зафиксирован простой baseline `LogisticRegression`. В ДЗ2 исследован вклад признаков `identity` и `C1/C2` на трёх одинаковых внутренних временных фолдах. Для ДЗ3 выбрана конфигурация `B_identity` — лучшая по заранее зафиксированной основной метрике ROC-AUC среди вариантов ДЗ2.

## Ключевые результаты

| Эксперимент | ROC-AUC | Average Precision |
|---|---:|---:|
| ДЗ1: baseline, внешний временной holdout | 0,74998 | 0,14182 |
| ДЗ2: A_baseline, среднее по трём внутренним фолдам | 0,74953 | 0,14121 |
| ДЗ2: B_identity, среднее по трём внутренним фолдам | **0,75252** | 0,17430 |
| ДЗ2: D_full, среднее по трём внутренним фолдам | 0,75126 | **0,23791** |
| ДЗ3: B_identity, воспроизведение на тех же трёх фолдах | **0,75252** | 0,17430 |

**Важно:** внешний holdout ДЗ1 и внутренние временные фолды ДЗ2/ДЗ3 — разные протоколы. Их значения нельзя трактовать как прямой прирост качества. ДЗ3 повторно оценивает выбранный вариант ДЗ2 на тех же фолдах и не является независимым финальным тестированием.

### Основные выводы EDA и диагностики

- В обучающей части ДЗ1 доля мошеннических транзакций — около **3,51%**, поэтому обычная accuracy малоинформативна.
- Сведения `identity` доступны не для каждой транзакции; доля мошенничества и качество модели различаются по наличию этих сведений.
- В ДЗ3 на третьем фолде при квоте проверки 1%: **Precision@1% = 43,39%**, **Recall@1% = 11,07%**. Это ограничивает полноту обнаружения при малой ёмкости проверки.
- При маскировке четырёх полей `identity` у 30% записей, где они были доступны, средний ROC-AUC снижается с **0,75252 до 0,73250**.
- Качество неоднородно по суммам операций, типам продукта и времени. Наблюдаемые различия не устанавливают причинные связи.

## Воспроизведение

Архив Kaggle с исходными данными не хранится в репозитории. Его необходимо получить согласно правилам конкурса и поместить в корень проекта как `ieee-fraud-detection.zip`. Точные зависимости и протоколы описаны в README каждого задания.

```bash
# ДЗ1 — ветка main (или ветки с более поздними заданиями)
python -m src.train --config configs/baseline.json
python -m src.evaluate --config configs/baseline.json

# ДЗ2 — ветка hw2-experiments (или hw3-diagnostics)
python -m src.hw2_experiments --config configs/hw2_experiments.json

# ДЗ3 — ветка hw3-diagnostics
python -m src.hw3_diagnostics --config configs/hw3_diagnostics.json
```

## История работ

- **ДЗ1:** [первоначальный коммит от 9 ноября 2026 года](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/commit/9ea13b7198); [последующие правки документации от 9 ноября](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/commit/f3d51157e6). [PR №2](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/2) создан позднее для удобного просмотра истории.
- **ДЗ2:** [PR №1 от 22 ноября 2026 года](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/1), [исходный коммит ДЗ2](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/commit/8a0cdcb5f8463c1f39a2727c1c89f09da1ae098d).
- **ДЗ3:** [PR №3 от 29 ноября 2026 года](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/pull/3), [коммит ДЗ3](https://github.com/AnastasiaButus/ieee-fraud-detection-ml-rnd/commit/9f2d464c3380).

Документационные изменения после сдачи выполняются отдельно и не меняют первоначальные экспериментальные результаты.

## Источники

- [IEEE-CIS Fraud Detection — Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection)
- [ML R&D — материалы курса](https://github.com/PikaChuChuMF/RnD-ML-Course-2026-2)
- Подробные методологические источники и информация о происхождении кода представлены в отдельных отчётах.
