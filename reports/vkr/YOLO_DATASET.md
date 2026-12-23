# Датасет препятствий и детектор YOLO11

## Постановка

По требованию преподавателя создан датасет изображений существующих препятствий streaming-коридора v3b по **800 кадров на каждое препятствие**, выполнена разметка, датасет загружен в **RoboFlow** и обучена модель **YOLO11** для определения типа препятствия и выбора стратегии облёта.

Источник геометрии — `gym_pybullet_drones/envs/VkrStreamingPursuitAviary.py`. В генератор добавлен опциональный `pattern_override` / `gate_override` в `_generate_chunk`, поэтому кадры получаются ровно из тех же построителей препятствий, что и полётная сцена.

## Классы и объём

| id | класс | визуальный признак | кадров (v1 / v2 / v3) |
|---:|---|---|---:|
| 0 | `left` | оранжевые боковые ворота, проём в левой половине (`gap_y < -0.6`) | 800 / 800 / 800 |
| 1 | `right` | оранжевые ворота, проём в правой половине (`gap_y > +0.6`) | 800 / 800 / 800 |
| 2 | `over` | голубые ворота, верхний проём (`gap_z ≥ 1.75`) | 800 / 800 / 800 |
| 3 | `under` | голубые ворота, нижний проём (`gap_z ≤ 0.95`) | 800 / 800 / 800 |
| 4 | `slalom` | два оранжевых воротных ряда с противоположными проёмами | 800 / 800 / 800 |
| 5 | `portal` | фиолетовая сплошная стена с круглым окном (`r = 0.50`, смещение по Y и Z) | 800 / 800 / 800 |
| 6 | `aperture` | безопасный проём (дополнительный бокс в каждом кадре) | 4800 / 5200 / 5600 |

| Версия | Изображений | Boxes | Multi-кадров | Split (train/valid/test) |
|---|---:|---:|---:|---|
| v1 | 4800 | 9600 | 0 | 3360 / 960 / 480 |
| v2 | 5200 | 11198 | 400 | 3640 / 1040 / 520 |
| **v3** | **5600** | **12796** | **800** | **3920 / 1120 / 560** |

Все изображения `640×480`, `FOV = 90°`. Генератор: `gym_pybullet_drones/examples/vkr_yolo_dataset.py`.

## Камера и разметка

- Камера совпадает с носовой gimbal-камерой `VkrPerceptionPursuitAviary._getDroneImages`: позиция на носу дрона, yaw сохраняется, roll/pitch выровнены.
- Для каждого кадра рандомизируются дистанция до ворот, положение дрона по Y/Z, yaw, небольшой roll/pitch, параметры проёма (внутри канонического диапазона класса), цвета препятствий и освещение (domain randomization); в v2/v3 добавлены multi-кадры с двумя препятствиями в поле зрения.
- Разметка **автоматическая**, без ручной отрисовки:
  - бокс препятствия — из маски сегментации `ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX` по body IDs препятствия;
  - бокс `aperture` — из проекции 3D-углов проёма (прямоугольник для `left/right/over/under/slalom`, описанный квадрат круглого окна для `portal`) через view/projection матрицы PyBullet.
- Экспорт: `train|valid|test/images/*.png`, `train|valid|test/labels/*.txt` (YOLO: `class xc yc w h`), `data.yaml`, `classes.txt`, `annotations_coco.json`, `metadata.csv`, `summary.json`.

## Загрузка в RoboFlow

- Workspace: `New Workspace` (slug `-njvcm`, тариф Pro).
- Проект: `vkr-obstacles-yolo11` (`object-detection`, лицензия MIT).
- Загружено: **4800 изображений (v1)**, `uploadErrors = 0`; счётчики классов совпали с локальными (`left/right/over/under/slalom/portal` по 800, `aperture` 4800).
- Есть только предупреждения `annotation:trimmed` для боксов, выходящих за границу кадра (они обрезаны по краю).
- Скрипт повторной загрузки: `gym_pybullet_drones/examples/vkr_roboflow_upload.py` (`ROBOFLOW_API_KEY` только из окружения).
- **Ограничение аккаунта:** автосозданный workspace имеет slug `-njvcm` (начинается с `-`), из-за чего REST/SDK-запросы вида `GET /-njvcm/vkr-obstacles-yolo11` возвращают 404 и не удаётся программно создать версию датасета. Для генерации версии/экспорта из RoboFlow нужно исправить slug workspace в веб-интерфейсе; сами изображения и аннотации в проекте присутствуют.
- API-ключ, использованный при загрузке, считается скомпрометированным (был приведён в чате) и подлежит ротации.

## Обучение YOLO11

Скрипт: `gym_pybullet_drones/examples/vkr_yolo_train.py`.
Конфигурация: `yolo11n.pt`, 30 эпох, `imgsz=640`, `batch=16`, AdamW, GPU RTX 4060, `fliplr=0` (горизонтальный flip менял бы `left ↔ right`), `workers=0` и `cache=ram` (обход ошибки Windows `WinError 1455` при запуске воркеров DataLoader).

| Версия / веса | valid mAP50 | valid mAP50-95 | test mAP50 | test mAP50-95 | test P / R | Inference |
|---|---:|---:|---:|---:|---|---:|
| v1 (`yolo11n_v1-2/weights/best.pt`) | 1.0000 | 0.9959 | 1.0000 | 0.9974 | 0.9979 / 1.0000 | 2.03 мс |
| v2 (`yolo11n_v2/weights/best.pt`) | — | — | 0.9971 | 0.9845 | 0.967 / 0.985 | ~2.2 мс |
| **v3 (`yolo11n_v3/weights/best.pt`)** | **0.9952** | **0.9816** | **0.9970** | **0.9825** | **0.990 / 0.960** | **2.2 мс** |

Веса, графики и `detection_metrics.json`: `results/vkr/yolo11/yolo11n_v1-2/`, `yolo11n_v2/`, `yolo11n_v3/`.

## Подбор порога/NMS и проверка на реальном коридоре

Бенчмарк `gym_pybullet_drones/examples/vkr_yolo_eval.py`: носовая камера `VkrPerceptionPursuitAviary`, `seed=6`, первые 4 препятствия (`left/right/over/under`), дистанции `1.5 / 2.5 / 3.5 / 5.0 м` × 3 смещения/yaw = **48 кадров**. Метрика — top-1 класс ближайшего препятствия с постобработкой «максимальная площадь obstacle-бокса + связанный `aperture`».

| Модель / конфиг | ok | wrong | none |
|---|---:|---:|---:|
| v1, `conf=0.25, iou=0.7, agnostic=False` | 22 | 25 | 1 |
| v2, `conf=0.25, iou=0.7, agnostic=False` | 32 | 16 | 0 |
| v2 best grid, `conf=0.55, iou=0.4, agnostic=True` | 32 | 15 | 1 |
| **v3, `conf=0.35, iou=0.45, agnostic=True`** | **37** | **10** | **1** |

Разбивка v3 (best): `left 9/12`, `right 8/12`, `over 12/12`, `under 8/12`.

Расширенная проверка на всех 6 паттернах (`--patterns 8`, 96 кадров, `results/vkr/yolo11/yolo11n_v3/corridor_eval.json`): `49/96` (`0.5104`), в том числе `over 11/12`, `portal 11/12`, `under 9/12`, `right 8/12`, `left 10/24`, **`slalom 0/24`**. Причина `slalom`: в реальном коридоре slalom состоит из двух последовательных воротных рядов и заметно отличается от канонического одиночного изображения в датасете; снижение `conf` до `0.10` без добавления таких кадров проблему не решает.

**Итоговый inference-конфиг:** `conf=0.35`, `iou=0.45`, `agnostic_nms=True`, `max_det=20`, постобработка:
1. из всех obstacle-детекций (`left…portal`) выбрать ближайшее препятствие = **максимальная площадь `w·h`** (tie-break по confidence);
2. связать с ним `aperture` по близости центра к центру obstacle-бокса (`≤ 0.45` нормированных координат), взять largest-area among nearby;
3. точка пролёта — центр связанного `aperture`; при отсутствии `aperture` использовать классовый fallback.

## Наблюдение и стратегия облёта на основе YOLO

Реализовано в `gym_pybullet_drones/envs/vkr_yolo_detector.py` (`YoloObstacleDetector`, `bypass_strategy`, `yolo_obs_vector`) и `gym_pybullet_drones/envs/VkrYoloPerceptionPursuitAviary.py`:

- **`VkrYoloPerceptionPursuitAviary`** (`ActionType.RPM`): расширяет 37-мерный CV-вектор (`VkrPerceptionPursuitAviary`) на **16 YOLO-признаков → `(1, 53)`**: `obstacle_visible`, one-hot из 6 классов, `conf`, `aperture_visible`, `aperture_ex/ey`, площадь `aperture`, оценка дистанции до ворот, рекомендации `vy_bias`, `vz_bias`, `speed_scale`. Инференс кэшируется на один кадр камеры (`IMG_CAPTURE_FREQ`), частота ≈ 15 Гц при ~2.2 мс/кадр.
- **Стратегия облёта** строится из центра `aperture` в координатах камеры: так как камера смотрит вдоль `+X`, а ось `+x` изображения соответствует `-Y` дрона, команда в теле дрона имеет вид `vy = -1.4·k_y·aperture_ex`, `vz = -1.4·k_z·aperture_ey`; коэффициенты `k_y/k_z` зависят от класса (`left/right/slalom` — боковые, `over/under` — вертикальные, `portal` — оба направления + большее замедление). При близком препятствии и большом смещении проёма `speed_scale` снижается до `0.35…0.85`. Если `aperture` не обнаружен, используется классовый fallback (влево/вправо/вверх/вниз по паттерну).
- **`VkrPidYoloPerceptionPursuitAviary`**: дополнительно подмешивает стратегию в высокоуровневое действие PPO (`vx *= speed_scale`, `vy += w·vy_bias`, `vz += w·vz_bias`, `w=0.35`) перед преобразованием DSLPID в RPM.
- Награда `reward_yolo` (вес `0.25` по умолчанию) поощряет обнаружение ближайшего препятствия и совмещение с проёмом; метрики `metric_yolo_*` пишутся в `info` и evaluation/continuous CSV.
- CLI: `--obs yolo` в `vkr_train_stream.py` и `vkr_play_stream.py`, флаги `--yolo-weights`, `--yolo-conf`, `--yolo-iou`, `--yolo-agnostic`, `--yolo-strategy-weight`, `--yolo-reward-weight`.
- Smoke-проверка (20 с continuous, `seed=6`, kin-учитель v3b, `--obs yolo --control pid`): при `yolo_strategy_weight=0.35` — `7.07 с`, `reward=321.9`, `final_error=0.63 м`; при `0.0` — `7.00 с`, `reward=260.2`, `final_error=1.30 м`. Оба прогона остановились по attitude-failure учителя (~7 с), без `collision/lost`; strategy улучшила удержание цели, но критерий 60 с для финальной `PPO + ActionType.RPM` политики остаётся отдельной задачей.

## Ограничения и следующий шаг

1. Исправить slug workspace в RoboFlow и создать версию датасета (v1 — ровно 800/класс; v3 — расширенная версия с multi-кадрами).
2. Для улучшения `slalom` и `left` на реальном коридоре нужна целевая итерация данных: добавить hard-negative кадры из настоящего коридора (два воротных ряда slalom, дальний общий вид с несколькими воротами, дальние ракурсы левых ворот) и переобучить v4; один только подбор conf/NMS эту проблему не закрывает.
3. Дальнейшая интеграция с финальной политикой `PPO + ActionType.RPM`: обучение/дообучение с `--obs yolo`, 8-с multiseed и 60-с continuous проверки без `collision/lost`.

## Воспроизведение

```powershell
py gym_pybullet_drones/examples/vkr_yolo_dataset.py --per-class 800 --multi 800 --tag v3
$env:ROBOFLOW_API_KEY = "..."
py gym_pybullet_drones/examples/vkr_roboflow_upload.py
py gym_pybullet_drones/examples/vkr_yolo_train.py --data results/vkr/yolo_dataset/v3/data.yaml --epochs 30 --name yolo11n_v3 --workers 0
py gym_pybullet_drones/examples/vkr_yolo_eval.py --weights results/vkr/yolo11/yolo11n_v3/weights/best.pt --patterns 8
```
