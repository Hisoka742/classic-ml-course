# Классическое машинное обучение: полный курс

[![CI](https://github.com/Hisoka742/Article-Introduction-to-Machine-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Hisoka742/Article-Introduction-to-Machine-Learning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Lessons](https://img.shields.io/badge/уроков-14-orange)

[English](README.md) · **Русский**

Практический курс по классическому машинному обучению: от линейной регрессии до градиентного бустинга, кластеризации и поиска аномалий. Каждый урок объединяет **интуицию, математику, реализацию с нуля на NumPy и рабочий процесс в scikit-learn**, с запускаемым кодом и упражнениями. Доступен на русском и английском.

![Смещение и разброс](assets/04_bias_variance.png)

## Чем курс отличается

- **Алгоритмы написаны с нуля и проверены против scikit-learn.** Пакет [`mlcourse`](mlcourse) реализует 15 алгоритмов на чистом NumPy: линейную, ridge- и логистическую регрессию, k-NN, наивный Байес, линейный SVM, деревья CART, случайный лес, градиентный бустинг, k-means, PCA и стандартные метрики. [20 тестов](tests) сверяют каждый с эталоном scikit-learn.
- **Настоящие числа, а не общие слова.** Каждый результат в уроках получен скриптом из [`examples/`](examples), который можно перезапустить.
- **Честная оценка на всех этапах.** Бейзлайны, пайплайны без утечек, кросс-валидация и тест, использованный один раз. В уроке 06 пайплайн с утечкой получает **87% точности на чистом шуме**.
- **Два языка.** Каждый урок есть на [русском](lessons/ru) и [английском](lessons/en) с одинаковой структурой.

## Программа

| № | Урок | Ключевые идеи | Код |
|---|---|---|---|
| 01 | [Что такое машинное обучение](lessons/ru/01-introduction.md) | типы задач, обобщение, цикл работы, бейзлайны | [скрипт](examples/01_ml_workflow.py) |
| 02 | [Подготовка данных](lessons/ru/02-data-preparation.md) | EDA, пропуски, кодирование, масштабирование, пайплайны | [скрипт](examples/02_data_preparation.py) |
| 03 | [Линейная регрессия](lessons/ru/03-linear-regression.md) | МНК, нормальное уравнение, градиентный спуск, метрики | [скрипт](examples/03_linear_regression.py) · [реализация](mlcourse/linear.py) |
| 04 | [Регуляризация](lessons/ru/04-regularization.md) | переобучение, смещение и разброс, Ridge, Lasso | [скрипт](examples/04_regularization.py) |
| 05 | [Логистическая регрессия](lessons/ru/05-logistic-regression.md) | сигмоида, log-loss, пороги, softmax | [скрипт](examples/05_logistic_regression.py) · [реализация](mlcourse/linear.py) |
| 06 | [Оценка моделей](lessons/ru/06-model-evaluation.md) | точность/полнота, ROC/PR, кросс-валидация, утечки | [скрипт](examples/06_model_evaluation.py) · [реализация](mlcourse/metrics.py) |
| 07 | [k-NN и наивный Байес](lessons/ru/07-knn-naive-bayes.md) | расстояния, проклятие размерности, теорема Байеса | [скрипт](examples/07_knn_naive_bayes.py) · [реализация](mlcourse/neighbors.py) |
| 08 | [Метод опорных векторов](lessons/ru/08-svm.md) | максимальный зазор, hinge loss, ядра | [скрипт](examples/08_svm.py) · [реализация](mlcourse/svm.py) |
| 09 | [Деревья решений](lessons/ru/09-decision-trees.md) | Джини, энтропия, CART, стрижка | [скрипт](examples/09_decision_trees.py) · [реализация](mlcourse/tree.py) |
| 10 | [Ансамбли](lessons/ru/10-ensembles.md) | бэггинг, случайный лес, градиентный бустинг, XGBoost/CatBoost | [скрипт](examples/10_ensembles.py) · [реализация](mlcourse/ensemble.py) |
| 11 | [Кластеризация](lessons/ru/11-clustering.md) | k-means++, выбор k, DBSCAN, иерархическая, GMM | [скрипт](examples/11_clustering.py) · [реализация](mlcourse/cluster.py) |
| 12 | [Снижение размерности](lessons/ru/12-dimensionality-reduction.md) | PCA через SVD, объяснённая дисперсия, t-SNE, UMAP | [скрипт](examples/12_dimensionality_reduction.py) · [реализация](mlcourse/decomposition.py) |
| 13 | [Поиск аномалий](lessons/ru/13-anomaly-detection.md) | гауссовская плотность, Isolation Forest, LOF | [скрипт](examples/13_anomaly_detection.py) |
| 14 | [Итоговый проект](lessons/ru/14-capstone.md) | выбор модели от начала до конца, порог, отчёт | [скрипт](examples/14_capstone.py) |

Все уроки устроены одинаково: цели → интуиция → математика → реализация с нуля → практика → ловушки → упражнения → литература.

## Быстрый старт

```bash
git clone https://github.com/Hisoka742/Article-Introduction-to-Machine-Learning.git
cd Article-Introduction-to-Machine-Learning
pip install -e ".[dev]"

pytest                                  # 20 тестов против scikit-learn
cd examples && python 03_linear_regression.py
```

Модели из `mlcourse` используются так же, как модели scikit-learn:

```python
import mlcourse as mc
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = mc.train_test_split(X, y, test_size=0.25, stratify=True, random_state=0)
forest = mc.RandomForestClassifier(n_estimators=60, random_state=0).fit(X_tr, y_tr)
print(mc.accuracy(y_te, forest.predict(X_te)), forest.oob_score_)
```

## Структура репозитория

```
lessons/en, lessons/ru   14 уроков на каждом языке
mlcourse/                реализации с нуля на NumPy
examples/                скрипт на каждый урок; сохраняет графики в assets/
tests/                   сверка всех реализаций со scikit-learn
assets/                  графики для уроков
docs/                    исходная вводная статья, из которой вырос курс
```

## Что нужно знать заранее

Основы Python и NumPy, школьный матанализ (производные) и линейная алгебра (векторы, умножение матриц), базовая теория вероятностей. Опыт в ML не нужен.

## Рекомендуемые книги

- G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning* — бесплатно онлайн.
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*.
- C. Bishop, *Pattern Recognition and Machine Learning*.
- К. В. Воронцов, курс лекций «Машинное обучение» (MachineLearning.ru).

## Автор

**Салман Атмания**, студент программы «Искусственный интеллект и наука о данных», Санкт-Петербургский государственный университет.
[GitHub](https://github.com/Hisoka742) · [Портфолио](https://hisoka742.github.io/?lang=ru)

Исправления и предложения приветствуются в issues и pull requests.

## Лицензия

Код и тексты распространяются по [лицензии MIT](LICENSE).
