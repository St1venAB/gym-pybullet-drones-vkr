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

## Архивный результат полного обучения (старая сцена)

Конфигурация: `obs=kin`, `control=pid`, `300000` шагов, `8` env, `seed=1`, CPU.

Каталог: `results/vkr/12.14.2026_17.20.17_stream_pid_kin_full/`

Итоговая оценка на 10 эпизодах по 8 с:

| Метрика | Значение |
|---|---:|
| success rate | `1.00` |
| mean reward | `538.11 ± 21.66` |
| mean final position error | `0.144 м` |
| mean min distance | `0.063 м` |
| collision rate | `0.00` |
| lost rate | `0.00` |
| mean reward_default | `349.92` |

Визуализация обученной модели: `3/3` успешных эпизода.

- `results/vkr/final_pid_visual/flight_ep00.png`
- `results/vkr/final_pid_visual/flight_ep01.png`
- `results/vkr/final_pid_visual/flight_ep02.png`
- `results/video-12.14.2026_17.25.58.mp4`
- `results/video-12.14.2026_17.26.07.mp4`
- `results/video-12.14.2026_17.26.16.mp4`

`reward_nir` в streaming-коридоре ожидаемо отрицательный, так как штрафует рост глобальной координаты `x`; для сравнения в этой задаче использовать `reward_expanded` и `reward_default`.

## Обновлённая сцена (v2)

Первая визуализация показала, что старая сцена была слишком простой: цель летела
почти прямо, а препятствия не перекрывали её траекторию. Сцена обновлена:

- цель чередует смещения влево/вправо и вверх/вниз между воротами;
- скорость меняется по сегментам в диапазоне `±20%`;
- с вероятностью `0.35` на новом сегменте цель возвращается назад по тому же маршруту;
- боковые стены и горизонтальные перекрытия оставляют проход только на траектории цели;
- `slalom` содержит два последовательных боковых прохода;
- награда `reward_forward` заменена на проект скорости дрона на скорость цели;
- добавлен `--continuous` режим: один полёт без reset и один видеофайл.

Проверка траектории цели за 30 с: диапазон `y` = `2.2 м`, диапазон `z` = `1.04 м`,
три смены направления движения.

## Полное обучение на обновлённой сцене (v2)

Конфигурация: `obs=kin`, `control=pid`, `500000` шагов, `8` env, `seed=1`, CPU;
`--maneuver-scale 1.0 --speed-variation 0.20 --reverse-prob 0.35`.

Каталог: `results/vkr/12.14.2026_17.40.41_stream_pid_kin_v2_full/`.

Итоговая оценка на 10 эпизодах по 8 с:

| Метрика | Значение |
|---|---:|
| success rate | `1.00` |
| mean reward | `558.70 ± 78.60` |
| mean final position error | `0.188 м` |
| mean min distance | `0.0335 м` |
| mean RMS position error | `1.245 м` |
| captured rate | `1.00` |
| collision rate | `0.00` |
| lost rate | `0.00` |
| mean reward_default | `342.78` |
| mean reward_nir | `-14958.51` |

Отрицательный `reward_nir` ожидаем: он штрафует рост глобальной координаты `x`
в streaming-коридоре. Для сравнения использовать `reward_expanded` и `reward_default`.

## Непрерывная визуализация v2

Запуск: `--continuous --duration-sec 60 --real-time 1`. Один reset, 1801 запись в
`results/vkr/final_pid_continuous/continuous.csv`, длительность `60.0 с`, без
разбиения на эпизоды.

- траектория дрона: `x = 0.00001…59.81 м`, то есть один непрерывный полёт без возврата к началу;
- цель: `y = -2.10…1.96 м` (диапазон `4.06 м`), `z = 0.79…2.12 м` (диапазон `1.34 м`);
- смена направления движения цели: `10` раз за 60 с;
- минимальная ошибка `0.019 м`, финальная ошибка `0.169 м`;
- `captured = 1`, `collision = 0`, `lost = 0`, суммарная награда `4297.3`.

Артефакты:

- `results/vkr/final_pid_continuous/continuous.csv`
- `results/vkr/final_pid_continuous/continuous_flight.png`
- `results/vkr/final_pid_continuous/continuous.mp4`
- исходная запись recorder: `results/video-12.14.2026_17.49.40.mp4`

Предыдущие три видео из раздела про старую сцену и все `*_stream_pid_kin_full`
результаты считать архивными: они не демонстрируют обновлённые манёвры цели,
эффективные препятствия и непрерывный полёт.

## Геометрия препятствий v3

v2-проёмы были слишком широкими, поэтому геометрия ужесточена и добавлен третий
тип препятствия:

- боковые проходы: `gap_half = 0.60 м` (ширина `1.20 м`), slalom — `0.65 м`
  (`1.30 м`);
- вертикальные ворота теперь имеют проёмы на `target_z ± 0.58 м`, полувысота
  проёма `0.42 м`. У пола/потолка остаётся один валидный проём, но он всё равно
  смещён от высоты цели на `0.58 м`;
- новый тип `portal` — сплошная стена, собранная из 48 вертикальных полос, с
  круглым окном радиуса `0.50 м`. Центр окна смещён на `1.20 м` в сторону,
  противоположную текущему `y` цели, и на `0.60 м` вверх/вниз в зависимости от
  высоты цели. Сам gate для `portal` тоже смещается по `y` и `z`;
- цикл паттернов расширен до `(left, right, over, under, slalom, portal)`, то есть
  `portal` встречается примерно каждые `30 м`.

Smoke-проверка `tmp/smoke_stream_v3.py`: все три семейства препятствий
присутствуют; боковые проёмы `0.60/0.65 м`; вертикальные проёмы смещены на
`0.58 м`; для `portal` при цели `(-0.23, 1.79)` центр окна находится в `(0.97, 1.19)`,
смещения `1.20 м` и `0.60 м`.

Все параметры вынесены в CLI-флаги:
`--lateral-gap-half`, `--slalom-gap-half`, `--vertical-gap-half`,
`--vertical-gap-offset`, `--portal-radius`, `--portal-offset-y`,
`--portal-offset-z`.

## Геометрия v3 и исправление бага проёмов

Геометрия ужесточена: боковые проходы `0.60 м` (slalom `0.65 м`), вертикальные
ворота с проёмами `0.42 м` и новый тип `portal` — стена с круглым окном
`r = 0.50 м`, требующая одновременного смещения по `y` и `z`.

При первом прогоне v3 обнаружен баг: для паттернов `over`/`under` проёмы
размещались на `target_z ± offset`, в то время как маршрут цели в зоне ворот
проходил на `target_z`. То есть стена перекрывала сам маршрут, и дрон не мог
пройти её, не отклонившись от цели. Исправление:

- основной проём вертикальных ворот центрируется на маршруте цели в момент
  прохода, дополнительный — на противоположной стороне;
- маршрут `over`/`under` теперь задаёт реальный вертикальный манёвр;
- окно `portal` центрируется на маршруте цели;
- добавлена награда `reward_gate` за проход вблизи безопасного проёма.

## Полное обучение на v3b (после фикса)

Конфигурация: `obs=kin`, `control=pid`, `600000` шагов, `8` env, `seed=1`,
`--vertical-gap-offset 0.65`. Каталог:
`results/vkr/12.16.2026_12.07.06_stream_pid_kin_v3b_full/`.

Оценка на 10 эпизодах по 8 с:

| Метрика | Значение |
|---|---:|
| success rate | `0.90` |
| mean reward | `414.64 ± 115.60` |
| mean final position error | `0.287 м` |
| mean min distance | `0.0845 м` |
| mean RMS position error | `1.353 м` |
| captured rate | `1.00` |
| collision rate | `0.00` |
| lost rate | `0.00` |

## Непрерывные прогоны v3b и критерий 60 с

| Прогон | Длительность | `x` | Причина остановки | collision / lost |
|---|---:|---:|---|---|
| `final_pid_continuous_v3b` (GUI, final) | `28.37 с` | `24.56 м` | safety-порог `pitch≈0.807 > 0.8` | `0 / 0` |
| `final_pid_continuous_v3b_best` (headless, best) | `44.90 с` | `39.0 м` | safety-порог `pitch≈-0.818` | `0 / 0` |
| `final_pid_continuous_v3b_best_gui` (GUI, best) | `16.77 с` | `18.85 м` | столкновение у `over`-ворот | `1 / 0` |

Safety-порог по наклону был снят как диагностический, а не аварийный
 crash-критерий. Повторный 60-с прогон best-модели headless всё равно остановился
на `17.1 с` у `over`-ворот (`x≈18.9`, `collision=1`). Такое расхождение между
прогонами объясняется разной случайной последовательностью манёвров цели при
`reset()` (в режиме воспроизведения seed явно не фиксируется).

**Критерий непрерывного 60-с полёта без `collision/lost` на v3b пока не закрыт.**
Требуется дообучение или дополнительная настройка `reward_gate`/скорости.

## Гибрид компьютерного зрения и RL

Реализован `VkrPerceptionPursuitAviary` — компактное наблюдение `(1, 37)`,
в котором политика не видит ground-truth координат цели:

- классический детектор красной цели по RGB-порогу с компонентами связности:
  `visible`, `ex`, `ey`, площадь/размер, confidence;
- оценка дистанции по depth-патчу в области цели и по кажущемуся размеру шара
  `d = 0.4 м` с эмпирической калибровкой;
- depth-fan `5×3` и IMU (15 значений);
- награда `reward_vision` за обнаружение, центрирование и удержание цели на
  расстоянии `2.5 м`;
- метрики `metric_target_visible/ex/ey/distance_est/distance_err/confidence`
  логируются в обучении и в continuous CSV.

Классы `VkrPidPerceptionPursuitAviary` (PPO+PID) и `VkrPerceptionPursuitAviary`
(PPO+RPM) подключены к `vkr_train_stream.py` и `vkr_play_stream.py` через
`--obs perception --control pid|rpm`. Smoke-проверки: кадр `128×96` захватывается,
детектор устойчиво находит шар на дистанциях `1.5–5 м`, обучение PPO стартует и
записывает все vision-метрики. Запущены полные прогоны `400000` шагов для
`pid` и `rpm` вариантов.

## Команды

```powershell
py -m gym_pybullet_drones.examples.vkr_pid_demo --episodes 1 --gui 1 --record 1

py -m gym_pybullet_drones.examples.vkr_train_stream --obs kin --control pid --timesteps 300000 --n-envs 8 --device cpu
py -m gym_pybullet_drones.examples.vkr_train_stream --obs perception --control pid --timesteps 300000 --device cpu
py -m gym_pybullet_drones.examples.vkr_train_stream --obs vision --control pid --timesteps 300000 --device cuda

py -m gym_pybullet_drones.examples.vkr_multiseed_stream --obs kin --control pid --seeds 1 2 3 4 5

py -m gym_pybullet_drones.examples.vkr_distill collect --teacher <pid_model> --control pid --output data/pid --steps 100000

py -m gym_pybullet_drones.examples.vkr_play_stream --model <pid_model> --obs kin --control pid --episodes 3 --gui 1 --record 1

py -m gym_pybullet_drones.examples.vkr_play_stream --model <pid_model> --obs kin --control pid --continuous --duration-sec 60 --gui 1 --record 1 --real-time 1
```

PID-режим является промежуточным: финальная политика и итоговые метрики ВКР
должны строиться на `ActionType.RPM`.
