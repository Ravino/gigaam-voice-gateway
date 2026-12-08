# GigaAM Voice Gateway

Локальный потоковый сервер распознавания русской речи. Он запускает GigaAM v4
RNNT с головой `e2e`, использует OpenVINO для энкодера и умеет считать
энкодер на Intel NPU. Клиенты подключаются по WebSocket и получают
накопительные черновики, а затем финальный текст.

Шлюз рассчитан на диктовку в другое локальное приложение. Он не принимает
аудио из сети, не записывает его на диск и не пишет в журнал его содержимое.
По умолчанию сервер слушает только `127.0.0.1`.

## Возможности

- Потоковый GigaAM v4 RNNT с пунктуацией и регистром.
- Пакеты по 100 мс и будущий контекст 160 мс по умолчанию.
- Устойчивый к обрывам промежуточный текст: последнее незаконченное слово
  придерживается до пробела или короткой паузы, поэтому экранный диктор не
  повторяет фрагменты.
- Финальный текст по всей произнесённой фразе.
- Гибридный движок без PyTorch: log-mel на NumPy, frontend и энкодер на
  OpenVINO, decoder и joint на onnxruntime.
- Откат между Intel NPU, встроенным GPU и CPU.
- Резервный потоковый режим на PyTorch, если ONNX или OpenVINO недоступны.
- Дополнительные backend-ы GigaAM v4 CTC и faster-whisper.
- Одна загруженная модель обслуживает несколько WebSocket-соединений.
- Пользовательский и системный systemd-юниты и необязательный drop-in для
  приоритетов.

## Требования

- Linux, x86-64.
- Python от 3.10 до 3.13.
- Около 600 МБ оперативной памяти для int8-модели; больше при работе
  резервного PyTorch-пути.
- Около 1 ГБ диска для рабочих файлов модели.
- Intel NPU не обязателен. Без него энкодер переходит на встроенный GPU или
  CPU. Резервный PyTorch-путь также работает на CPU.

## Быстрый старт

```sh
git clone https://github.com/Ravino/gigaam-voice-gateway.git
cd gigaam-voice-gateway

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e '.[rnnt,openvino]'
```

Для варианта только на CPU установите сначала CPU-сборки PyTorch, чтобы не
тянуть большие пакеты CUDA:

```sh
.venv/bin/pip install torch torchaudio \
    --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[rnnt,openvino]'
```

Скачайте релиз модели и проверьте контрольные суммы:

```sh
scripts/download_models.sh
```

Создайте локальный файл окружения и запустите сервер:

```sh
cp .env.example .env
set -a
. ./.env
set +a
.venv/bin/python server.py
```

Сервер слушает `127.0.0.1:8788`. Проверьте его из другого терминала:

```sh
curl -s http://127.0.0.1:8788/health
```

Отправьте WAV-файл 16 кГц, mono, 16 бит через голосовой WebSocket:

```sh
.venv/bin/python tools/bench/rnnt_ws_test.py sample.wav
```

Клиент печатает промежуточные обновления и финальный текст. Формат сообщений
описан в `docs/protocol.md`.

## Модели

Веса моделей публикуются как файлы релиза, а не как файлы git.
`scripts/download_models.sh` скачивает релиз `models-v1` в каталог `models/`
и проверяет каждый файл по `SHA256SUMS`.

В релиз входят:

- контрольная точка GigaAM v4 RNNT и токенизаторы для резервного
  PyTorch-пути;
- потоковый ONNX-набор: frontend, decoder, joint, токенизатор, манифест и
  конфигурация;
- энкодер OpenVINO с weight-only int8 в виде `.xml` и `.bin`.

Полноточный энкодер не публикуется, потому что для работы он не нужен.
Список файлов, размеры, экспорт, сжатие и замечания по оборудованию
приведены в `docs/models.md`.

## Настройка

Параметры читаются из переменных окружения с префиксом `VOICE_`.
Systemd-юнит использует файл окружения; при ручном запуске можно экспортировать
тот же файл. Основные переменные:

| Переменная | Значение по умолчанию | Назначение |
| --- | --- | --- |
| `VOICE_GATEWAY_HOST` | `127.0.0.1` | Адрес прослушивания |
| `VOICE_GATEWAY_PORT` | `8788` | Порт |
| `VOICE_STT_BACKEND` | `gigaam-rnnt` | `gigaam-rnnt`, `gigaam` или `whisper` |
| `VOICE_STT_MODEL` | зависит от backend | Имя модели Whisper |
| `VOICE_STT_LANGUAGE` | `ru` | Язык по умолчанию для Whisper |
| `VOICE_STT_MAX_CONCURRENCY` | `2` | Предел одновременного распознавания |
| `VOICE_STT_CPU_THREADS` | `4` | Потоки PyTorch и onnxruntime |
| `VOICE_MODEL_DIR` | `./models` | Корень моделей |
| `VOICE_GIGAAM_RNNT_DIR` | `<корень>/gigaam-v4-rnnt` | Каталог контрольной точки |
| `VOICE_GIGAAM_RNNT_ONNX_DIR` | `<корень>/gigaam-v4-rnnt-onnx` | Каталог ONNX-набора |
| `VOICE_RNNT_ONNX_PREFIX` | `v4_rnnt_dynamic` | Префикс файлов ONNX |
| `VOICE_RNNT_ONNX_DEVICE` | `NPU` | Устройство OpenVINO, затем `GPU.0`, затем `CPU` |
| `VOICE_RNNT_ONNX_STEP` | не задана | Путь к энкодеру; укажите int8 `.xml` |
| `VOICE_RNNT_ENGINE` | `auto` | `auto`, `numpy`, `onnx` или `torch` |
| `VOICE_RNNT_CONTEXT_MS` | `160` | 160, 320 или 640 мс будущего контекста |
| `VOICE_RNNT_PACKET_MS` | `100` | Размер потокового пакета |
| `VOICE_STT_INTERIM_HOLD` | `0.3` | Секунды до показа последнего слова |

Перед загрузкой модели сервер выставляет `OMP_WAIT_POLICY=passive` и
`GOMP_SPINCOUNT=0`. Эти параметры не дают потокам OpenMP крутиться между
пакетами и важны для нагрузки на CPU. Полный набор переменных, включая
необязательные настройки CTC и Whisper, приведён в `.env.example`.

Относительные пути разрешаются от рабочего каталога. Если служба запускается
из другого каталога, используйте абсолютные пути.

## Запуск как пользовательская служба

Пример юнита предполагает, что репозиторий находится в
`~/gigaam-voice-gateway`, а файл окружения — в
`~/.config/gigaam-voice-gateway/env`:

```sh
mkdir -p ~/.config/systemd/user ~/.config/gigaam-voice-gateway
cp systemd/gigaam-voice-gateway.service ~/.config/systemd/user/
cp .env.example ~/.config/gigaam-voice-gateway/env
```

Отредактируйте файл окружения, затем выполните:

```sh
systemctl --user daemon-reload
systemctl --user enable --now gigaam-voice-gateway
systemctl --user status gigaam-voice-gateway
```

Чтобы служба запускалась при загрузке системы без активного входа
пользователя:

```sh
loginctl enable-linger "$USER"
```

Необязательный drop-in добавляет меньший nice, больший вес CPU и привязку к
ядрам:

```sh
mkdir -p ~/.config/systemd/user/gigaam-voice-gateway.service.d
cp systemd/10-performance.conf.example \
    ~/.config/systemd/user/gigaam-voice-gateway.service.d/10-performance.conf
systemctl --user daemon-reload
systemctl --user restart gigaam-voice-gateway
```

Сначала прочитайте комментарии в примере. Привязка к ядрам зависит от
машины, а отрицательный nice требует привилегий.

## Запуск как системная служба

Системный юнит нужен, когда шлюз должен запускаться при загрузке системы и
не должен зависеть от linger пользователя. Служба работает от имени учётной
записи, которой принадлежит репозиторий:

```sh
sudo install -m 0644 systemd/gigaam-voice-gateway.system.service \
    /etc/systemd/system/gigaam-voice-gateway.service
sudoedit /etc/systemd/system/gigaam-voice-gateway.service
```

Замените `myuser` в `User=`, `Group=`, `WorkingDirectory=`,
`EnvironmentFile=`, `ExecStart=` и `ReadWritePaths=` на реальную учётную
запись и пути. Файл окружения тот же, что и для пользовательского юнита.
Затем выполните:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now gigaam-voice-gateway
systemctl status gigaam-voice-gateway
sudo journalctl -u gigaam-voice-gateway -b --no-pager
```

Юнит использует `WantedBy=multi-user.target`, поэтому запускается при
загрузке системы без сеанса входа. Не включайте одновременно
пользовательский юнит: оба занимают порт 8788. В системном юните `%h`
указывает на `/root`, поэтому все пути записаны явно.

Необязательный drop-in для приоритетов работает и для системного юнита.
Установите его в `/etc/systemd/system/gigaam-voice-gateway.service.d/` и
перезагрузите конфигурацию командой `sudo systemctl daemon-reload`.
`Nice=-10` применяется systemd до смены пользователя; если служба всё же
не запускается, уберите эту строку.

## Протокол WebSocket

Голосовая точка:

```text
ws://127.0.0.1:8788/api/ws/speech_to_text/voice_stream?language=ru
```

Отправляйте бинарные кадры с сырым PCM: 16 кГц, mono, знаковые 16 бит
little-endian, без заголовка WAV. В конце отправьте
`{"type": "CloseStream"}`. Сервер присылает накопительные черновики
`TranscriptInterim`, при необходимости финальный `TranscriptText` и
обязательный `TranscriptEndpoint`. Подробности — в `docs/protocol.md`.

## Производительность

На проверенной машине с энкодером на NPU движок без PyTorch распознал
21,12 с речи при контексте 160 мс примерно за 1,0 с процессорного времени
в плотном прогоне (RTF 0,14); движок с PyTorch затратил 1,33 с (RTF 0,16)
и дал тот же текст. После загрузки int8-энкодера служба занимала около
480 МБ резидентной памяти (около 360 МБ PSS) против 700 МБ (531 МБ PSS)
у движка с PyTorch; модель загружается примерно за 0,9 с. В режиме
системной службы после перезагрузки процесс занимал около 486 МБ RSS и
473 МБ PSS; cgroup показывал 1,09 ГиБ, потому что около 930 МБ приходилось
на страничный кэш файлов модели, который ядро освобождает при нехватке
памяти. Живой прогон
через WebSocket в реальном времени дал 38 черновиков и отправил
`TranscriptEndpoint` через 36 мс после конца аудио. При 160 мс энкодер
запускается вдвое чаще, чем при 320 мс; на NPU это по-прежнему несколько
процентов одного ядра.

WER при контексте 320 мс составил 0,00 % на `fleurs-21`, 1,82 % на
`fleurs-33`, 0,96 % на `fleurs-cont-54` и 2,88 % на `fleurs-repeat-60`.
Контекст 160 мс, который теперь используется по умолчанию, даёт на этих
записях на несколько ошибок границ слов больше (5,56 %, 5,45 %, 3,85 % и
5,77 %). Он выбран потому, что показывает каждое слово примерно на
0,15–0,2 с раньше. Контекст 640 мс исправил одну оставшуюся ошибку, но
добавляет задержку и даёт меньше черновиков. Таблицы, подтверждение работы
NPU и отклонённые эксперименты — в `docs/benchmarks.md`.

Эти числа зависят от машины. Основную задержку задаёт алгоритм: 160 мс
будущего контекста плюс 160 мс чанка по умолчанию.

## Безопасность и приватность

- В сервере нет аутентификации. Держите его на loopback или ставьте перед
  ним прокси с аутентификацией.
- Аудио обрабатывается в памяти и не записывается на диск.
- Содержимое аудио не попадает в журнал.
- Systemd-юниты используют `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=full`
  и домашний каталог только для чтения; запись разрешена только в кэш.
- Файлы моделей открываются только для чтения.

## Разработка

```sh
.venv/bin/pip install -e '.[dev]'
.venv/bin/ruff check .
.venv/bin/python -m unittest tests.test_server -v
```

Тесты проверяют вспомогательные функции запросов и стабилизацию текста без
загрузки модели. Непрерывная интеграция запускает те же команды на Python
3.10 и 3.13.

## Лицензия

Код шлюза распространяется по лицензии MIT; см. `LICENSE`. Код и веса
GigaAM v4 распространяются по лицензии MIT, автор — Giga. Эталонные
транскрипции FLEURS, используемые инструментами бенчмарка, распространяются
по лицензии CC BY 4.0. Атрибуция — в `THIRD_PARTY_LICENSES.md` и
`tools/bench/README.md`.

## Благодарности

- GigaAM v4 — Giga и участники проекта GigaAM.
- OpenVINO — Intel.
- onnxruntime — Microsoft.
- FLEURS — Google Research.
