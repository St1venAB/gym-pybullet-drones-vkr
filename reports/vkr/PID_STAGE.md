# PID-этап streaming pursuit

## Идея

Промежуточный упрощённый режим обучения: PPO выбирает высокоуровневую команду
(желаемую скорость и yaw-rate), а `DSLPIDControl` преобразует её в RPM. Это
позволяет быстрее проверить среду, камеру и целевую траекторию до перехода к
финальной RPM-политике.

## Реализация

- `VkrPidGuidedMixin` — общий конвертер действий, ограничение ускорения, сброс PID-состояния.
- `VkrPidStreamingPursuitAviary` — KIN-наблюдение `(1, 93)`.
- `VkrPidPerceptionPursuitAviary` — perception-наблюдение `(1, 34)`.
- `VkrPidVisionPursuitAviary` — RGB `3x96x128` + IMU.
- Действие PPO — 4 числа в `[-1, 1]`: `(vx, vy, vz, yaw_rate)`.

## Smoke-проверки

- PID-эксперт без RL: 8 с, цель захвачена, столкновений нет, `min_distance ≈ 0.258 м`.
- PPO+PID (`kin`, 2048 шагов): обучение и оценка завершились без ошибок.
- PPO+PID (`perception`, 128 шагов): обучение завершилось без ошибок.
- PPO+PID (`vision`, 128 шагов): обучение завершилось без ошибок.
- `vkr_distill collect --control pid`: 100 кадров записаны успешно.
- `vkr_play_stream --control pid`: воспроизведение модели завершилось без ошибок.

## Команды

```powershell
py -m gym_pybullet_drones.examples.vkr_pid_demo --episodes 1 --gui 1 --record 1

py -m gym_pybullet_drones.examples.vkr_train_stream --obs kin --control pid --timesteps 300000 --n-envs 8 --device cpu
py -m gym_pybullet_drones.examples.vkr_train_stream --obs perception --control pid --timesteps 300000 --device cpu
py -m gym_pybullet_drones.examples.vkr_train_stream --obs vision --control pid --timesteps 300000 --device cuda

py -m gym_pybullet_drones.examples.vkr_multiseed_stream --obs kin --control pid --seeds 1 2 3 4 5

py -m gym_pybullet_drones.examples.vkr_distill collect --teacher <pid_model> --control pid --output data/pid --steps 100000

py -m gym_pybullet_drones.examples.vkr_play_stream --model <pid_model> --obs kin --control pid --episodes 3 --gui 1 --record 1
```

PID-режим является промежуточным: финальная политика и итоговые метрики ВКР
должны строиться на `ActionType.RPM`.
