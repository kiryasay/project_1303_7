# DQN Project

Проект реализует и сравнивает несколько вариантов алгоритма DQN:

- Dueling Networks;
- Multi-step learning;
- Distributional RL.

В качестве окружений используются:

- LunarLander-v3;
- MountainCar-v0.

Готовые библиотеки для обучения с подкреплением не используются. Алгоритмы реализованы вручную на PyTorch, а среды берутся из Gymnasium.

## Структура проекта

- `rl_dqn/algorithms/agent.py` - агент DQN и логика обновления сетей;
- `rl_dqn/algorithms/models.py` - Q-сети, включая dueling и distributional варианты;
- `rl_dqn/algorithms/replay.py` - replay buffer и multi-step buffer;
- `rl_dqn/train_dqn.py` - запуск обучения одной конфигурации;
- `rl_dqn/compare_dqn.py` - запуск сравнения всех вариантов;
- `configs/dqn.yaml` - параметры экспериментов;
- `runs/dqn_compare` - сохраненные результаты экспериментов.

## Запуск

Установка зависимостей:

```bash
pip install -e .
```

Запуск сравнения:

```bash
python -m rl_dqn.compare_dqn
```

Запуск одной конфигурации:

```bash
python -m rl_dqn.train_dqn --env-id LunarLander-v3 --variant dueling
```

Доступные варианты:

- `dueling`;
- `multi_step`;
- `distributional`.

## Результаты

После запуска сравнения результаты сохраняются в папку:

```text
runs/dqn_compare
```

Основные файлы:

- `comparison.csv` - итоговая таблица сравнения;
- `comparison.json` - результаты в формате JSON;
- `comparison.png` - график сравнения;
- `learning_curves.png` - кривые обучения;
- `results_report.md` - краткий отчет по результатам.
