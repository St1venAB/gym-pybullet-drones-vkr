# Датасет препятствий и детектор YOLO11

## Постановка

По требованию преподавателя создан датасет изображений существующих препятствий streaming-коридора v3b по **800 кадров на каждое препятствие**, выполнена разметка, датасет загружен в **RoboFlow** и обучена модель **YOLO11** для определения типа препятствия и выбора стратегии облёта.

Источник геометрии — `gym_pybullet_drones/envs/VkrStreamingPursuitAviary.py`. В генератор добавлен опциональный `pattern_override` / `gate_override` в `_generate_chunk`, поэтому кадры получаются ровно из тех же построителей препятствий, что и полётная сцена.

## Классы и объём

| id | класс | визуальный признак | кадров |
|---:|---|---|---:|
| 0 | `left` | оранжевые боковые ворота, проём в левой половине (`gap_y < -0.6`) | 800 |
| 1 | `right` | оранжевые ворота, проём в правой половине (`gap_y > +0.6`) | 800 |
| 2 | `over` | голубые ворота, верхний проём (`gap_z ≥ 1.75`) | 800 |
| 3 | `under` | голубые ворота, нижний проём (`gap_z ≤ 0.95`) | 800 |
| 4 | `slalom` | два оранжевых воротных ряда с противоположными проёмами | 800 |
| 5 | `portal` | фиолетовая сплошная стена с круглым окном (`r = 0.50`, смещение по Y и Z) | 800 |
| 6 | `aperture` | безопасный проём (дополнительный бокс в каждом кадре) | 4800 |

Итого **4800 изображений** и **9600 bounding box** (`640×480`, `FOV = 90°`). Разбиение: `train 3360 / valid 960 / test 480` (70/20/10, стратифицировано по классам).

## Камера и разметка

- Камера совпадает с носовой gimbal-камерой `VkrPerceptionPursuitAviary._getDroneImages`: позиция на носу дрона, yaw сохраняется, roll/pitch выровнены.
- Для каждого кадра рандомизируются дистанция до ворот (1.8–8.0 м), положение дрона по Y/Z, yaw, небольшой roll/pitch, а также параметры проёма — внутри канонического диапазона класса.
- Разметка **автоматическая**, без ручной отрисовки:
  - бокс препятствия — из маски сегментации `ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX` по body IDs препятствия;
  - бокс `aperture` — из проекции 3D-углов проёма (прямоугольник для `left/right/over/under/slalom`, описанный квадрат круглого окна для `portal`) через view/projection матрицы PyBullet.
- Экспорт: `train|valid|test/images/*.png`, `train|valid|test/labels/*.txt` (YOLO: `class xc yc w h`), `data.yaml`, `classes.txt`, `annotations_coco.json`, `metadata.csv`, `summary.json`.

Генератор: `gym_pybullet_drones/examples/vkr_yolo_dataset.py`.

## Загрузка в RoboFlow

- Workspace: `New Workspace` (slug `-njvcm`, тариф Pro).
- Проект: `vkr-obstacles-yolo11` (`object-detection`, лицензия MIT).
- Загружено: **4800 изображений**, `uploadErrors = 0`; счётчики классов совпали с локальными (`left/right/over/under/slalom/portal` по 800, `aperture` 4800).
- Есть только предупреждения `annotation:trimmed` для боксов, выходящих за границу кадра (они обрезаны по краю).
- Скрипт повторной загрузки: `gym_pybullet_drones/examples/vkr_roboflow_upload.py` (`ROBOFLOW_API_KEY` из окружения).
- **Ограничение аккаунта:** автосозданный workspace имеет slug `-njvcm` (начинается с `-`), из-за чего REST/SDK-запросы вида `GET /-njvcm/vkr-obstacles-yolo11` возвращают 404 и не удаётся программно создать версию датасета. Для генерации версии/экспорта из RoboFlow нужно исправить slug workspace в веб-интерфейсе; сами изображения и аннотации в проекте присутствуют.

## Обучение YOLO11

Скрипт: `gym_pybullet_drones/examples/vkr_yolo_train.py`.

Конфигурация: `yolo11n.pt`, 30 эпох, `imgsz=640`, `batch=16`, AdamW, GPU RTX 4060, `fliplr=0` (горизонтальный отражённый flip менял бы `left ↔ right`), `workers=0` и `cache=ram` (обход ошибки Windows `WinError 1455` при запуске воркеров DataLoader). Время обучения 1660 с (~27.7 мин).

Метрики (`detection_metrics.json`):

| Выборка | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| valid | 0.9983 | 1.0000 | 1.0000 | 0.9959 |
| test | 0.9979 | 1.0000 | 1.0000 | 0.9974 |

Per-class AP50 / AP50-95 на test: `left`, `right`, `over`, `under`, `slalom`, `portal` — `1.000 / 1.000`; `aperture` — `1.000 / 0.982`.

Скорость инференса на 640×480: `2.03 мс` inference + `0.17 мс` preprocess + `0.60 мс` postprocess ≈ **2.8 мс/кадр (~350 FPS)**.

Веса и графики: `results/vkr/yolo11/yolo11n_v1-2/weights/best.pt`, `results.csv`, `confusion_matrix.png`, `BoxPR_curve.png`, `detection_metrics.json`.

## Ограничения и следующий шаг

Близкие к единице метрики объясняются чистым синтетическим распределением: один канонический препятственный модуль в кадре, точная сегментационная разметка, без перекрытий несколькими воротами и доменной рандомизации освещения/текстур.

Проверка переноса на настоящий streaming-коридор (`seed=6`, дрон за 2.5 м до ворот, носовая камера 640×480):

| истина | детекция YOLO11n |
|---|---|
| `left` | `left` 0.91, `aperture` 0.49 |
| `right` | `slalom` 0.93, `aperture` 0.94 (в кадре видны два ворота подряд) |
| `over` | `over` 0.52, `aperture` 0.92 |
| `under` | `under` 0.94, `aperture` 0.82 |

То есть в одиночном кадре на старте коридора возможны ложные срабатывания (`portal` при удалённом общем виде), а при двух видимых оранжевых воротах `right` путается с `slalom`. Это ожидаемое следствие обучающего распределения «один модуль на кадр».

Перед встраиванием в контур управления дрона желательно:
1. исправить slug workspace в RoboFlow и создать версию датасета;
2. добавить кадры с несколькими препятствиями в кадре и более широкой рандомизацией ракурса/освещения;
3. подключить класс + бокс `aperture` к стратегии облёта (целевая точка проёма) и к наблюдению `PPO + ActionType.RPM`, затем провести 8-с multiseed и 60-с continuous проверки.

## Воспроизведение

```powershell
py gym_pybullet_drones/examples/vkr_yolo_dataset.py --per-class 800 --tag v1
$env:ROBOFLOW_API_KEY = "..."
py gym_pybullet_drones/examples/vkr_roboflow_upload.py
py gym_pybullet_drones/examples/vkr_yolo_train.py --epochs 30 --name yolo11n_v1 --workers 0
```
