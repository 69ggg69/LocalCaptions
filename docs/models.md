# Локальные модели и проверка ML

Приложение использует реальные нейросети: GigaAM-v4 и альтернативный T-one для потокового русского текста, CAM++ для голосовых векторов, Silero VAD для проверки речи и Nemotron для FULL. Модели входят в APK: установка и первый запуск возможны в авиарежиме. При первом запуске файлы копируются в `noBackupFilesDir/models`; каждый файл проверяется по размеру и SHA-256 до атомарного переименования. Для APK и рабочих копий моделей требуется несколько ГБ диска; для установки с временными копиями следует оставить не менее 5 ГБ свободного места. Сырые записи и векторы не передаются в сеть.

| Компонент | Закреплённая версия | Runtime | Объём весов | Лицензия |
|---|---|---|---:|---|
| GigaAM-v4 e2e streaming 160 ms | `180301a192bb45bc2b2ca122e0d4aab24ffe7a96` | ONNX Runtime 1.32.0, CPU, 2 потока | 958 734 546 байт с frontend/metadata | MIT |
| T-one CTC, русский | Sherpa export 2025-09-08 | Sherpa-ONNX 2.0.3, CPU, 2 потока | 144 193 702 байта + токены | Apache-2.0 |
| CAM++ zh/en advanced | Sherpa release artifact, SHA в каталоге | Sherpa-ONNX 2.0.3, CPU | 28 281 165 байт | Apache-2.0 |
| TitaNet Small, эксперимент | NeMo 1.19.0 / Sherpa ONNX | Sherpa-ONNX 2.0.3, CPU | 40 257 283 байт | Apache-2.0 (карточка NGC ссылается на NeMo) |
| Silero VAD | v5.0 | Sherpa-ONNX 2.0.3, CPU | 2,3 МБ | MIT |
| Nemotron-3-Diarization LiteRT | `c6e48fcb3519be365babc7bd74e3e0ae2dc5c855` | LiteRT 2.2.0, CompiledModel GPU FP32 | 200 927 516 байт с таблицами | OpenMDW-1.1 |

Точные размеры всех файлов, контрольные суммы, прямые источники и ABI находятся в `app/src/main/assets/models/catalog.json`. Оригинальные лицензии и NOTICE поставляются в `assets/models/licenses/` и `third_party/`. Контрольные суммы графов и таблиц Nemotron сверены с опубликованным `SHA256SUMS` закреплённой ревизии. Sherpa AAR загружен из официального релиза; его SHA закреплён в `tools/provision_models.py`.

## Воспроизводимая установка

Из корня проекта:

```bash
python tools/provision_models.py
# Если модели отсутствуют или повреждены; скачивает только данные и AAR:
python tools/provision_models.py --download
```

Скрипт не исполняет удалённый код. Архив T-one читается только по заранее перечисленным обычным файлам; пути и ссылки архива не извлекаются. Несовпадение SHA останавливает установку. Сетевой доступ нужен для восстановления артефактов и первоначальной сборки зависимостей Gradle, затем APK работает без сети.

## Что реализовано в адаптерах

`StreamingAsr` предоставляет `start`, `acceptAudio`, `partialResult`, `finalResult`, `flush`, `reset`, `close`. T-one сохраняет нативный `OnlineStream` между блоками PCM. Вход приложения 16 кГц, модель работает с 8 кГц; ресемплинг сохраняет состояние внутри Sherpa. На старте добавляется 0,3 с контекста, при завершении 0,6 с; этот технический контекст не меняет таймкоды разговора. Сброс создаёт новое поколение идентификаторов сегментов, поэтому пропуск PCM не перезаписывает прежний текст.

Sherpa возвращает временные отметки символов CTC с шагом 30 мс. Адаптер сужает границы сегмента по первому/последнему токену и убирает технический padding. JNI не передаёт `start_time`: он точно восстановлен счётчиком реально выполненных 300-мс decode-шагов; `tools/check_tone_timing.py` сверяет этот счётчик с нативным JSON на каждом пакете двух fixture-записей и через три сегмента/reset, результат в `docs/tone-timing-verification.json`. CTC emission frame не является точной акустической границей слова: `words=[]`, `exactWordTimings=false`, сегмент остаётся приблизительным. Нельзя использовать их для точного вырезания отдельных слов исключённого голоса. При смене собеседника/смешанном сегменте фильтр обязан сохранять неуверенный текст.

`SherpaEmbedding` вычисляет и L2-нормализует настоящий 192-мерный CAM++ embedding. Идентификатор профиля: `campplus`, версия: `zh-en-16k-advanced-2023`. Поддержка русских бытовых голосов требует локальной калибровки: название zh/en описывает обучение модели, а не доказанную точность для русского. Порог сходства не является вероятностью личности. Короткую, зашумлённую и смешанную речь нельзя автоматически сохранять как профиль.

`SileroSpeechGate.speechFraction()` оценивает долю речевых 512-сэмпловых окон в независимом фрагменте 16 кГц и сбрасывает рекуррентное состояние между фрагментами. VAD определяет наличие речи; он не доказывает отсутствие другого говорящего и не заменяет проверку качества регистрации.

`NemotronFullDiarizer` использует два реальных LiteRT-графа, frontend log-mel, speaker cache/AOSC и FIFO. Пресет `low_latency`: первый результат после примерно 1,04 с аудио плюс вычисления, шаг 0,72 с, до восьми слотов. Слот получает новый сессионный ID после смены режима, сброса или пропуска аудио. Активность выдаётся интервалами по сетке 10 мс; overlap отмечается при одновременной активности нескольких выходов модели. Это диаризация, она не разделяет голосовую смесь для ASR.

Все GPU-операции, включая создание и закрытие, выполняются на одном выделенном потоке. Запрашивается FP32 GPU, без скрытого CPU fallback. Если граф не компилируется на конкретном GPU, адаптер сообщает ошибку, а UI предлагает LITE или «Только текст». Nemotron-порт upstream тестировался на Galaxy S26. В этом проекте настоящий GPU inference и совместная работа проверены на OnePlus 15; технические отчёты находятся в docs/results. Galaxy S24 Ultra не предоставлен и не проверен. Показатели upstream не считаются результатом этого проекта.

Оригинальный мобильный frontend сохранял весь PCM и mel-кэш. В адаптации история удаляется после последнего нуждающегося в ней перекрывающегося окна; speaker cache/FIFO сохранены. JVM-тест сравнивает каждый mel-элемент с неусечённой обработкой 35-секундного сигнала, включая look-ahead и хвост, и проверяет ограниченный размер истории.

## Тесты

CPU smoke на Linux с реальными весами:

```bash
python -m venv .venv-ml
.venv-ml/bin/pip install sherpa-onnx==2.0.3 numpy
.venv-ml/bin/python tools/smoke_models.py --json docs/ml-cpu-smoke.json
```

Проверяются SHA всех весов, 100-мс streaming-пакеты T-one, промежуточные обновления, финальный русский текст из официального `0.wav`, пригодный 192D CAM++ вектор и обнаружение речи Silero. Контрольная фраза: «ну сейчас к тебе приедет бригада давай давай я жду». Успешный запуск зафиксирован в `docs/ml-cpu-smoke.json`; это тест CPU компьютера, а не показатель Android.

```bash
./gradlew :app:testDebugUnitTest --tests org.localcaptions.ml.NemotronStreamingMemoryTest
./gradlew :app:connectedDebugAndroidTest -Pandroid.testInstrumentationRunnerArguments.class=org.localcaptions.ml.InferenceSmokeTest
```

Android-тесты выполняют настоящий JNI/LiteRT inference: partial/final T-one, CAM++ и Silero speech/silence, FULL GPU с двумя независимыми streaming-эпохами. GPU-тест требует ARM64 устройства с совместимым драйвером. Тест не подменяет падение GPU пустым результатом. Для производительности и DER нужен согласованный набор многоголосых русских разговоров; одиночный fixture проверяет интеграцию.

## GigaAM-v4: настоящий мобильный streaming RNNT

[Официальная модель](https://huggingface.co/ai-sage/GigaAM-v4/tree/180301a192bb45bc2b2ca122e0d4aab24ffe7a96) закреплена на revision `180301a192bb45bc2b2ca122e0d4aab24ffe7a96`, MIT. `GigaAMV4Asr` реализует `StreamingAsr`; `gigaam/GigaAmEngine.java` выполняет четыре настоящих ONNX-графа в **ONNX Runtime 1.32.0 CPU**, e2e head, future context 160 ms, FP32. Вход — последовательные mono 16 kHz PCM float packets. Сохраняются четыре frontend caches, 54 encoder caches, position/valid, PCM/mel хвосты, RNNT hidden/cell/label/prediction. Native model не сбрасывается между логическими финальными субтитрами. После публикации engine удаляет подтверждённый префикс token/frame/text ledger; предыдущая метка, RNNT h/c/prediction и absolute frameOffset сохраняются. Частично опубликованный token остаётся с точным UTF-16 char offset. Необработанный текст ограничен 4096 tokens как защитой от потребителя, который не подтверждает префиксы; обычный 5-секундный сегмент существенно меньше.

Frontend использует исходные torchaudio periodic Hann 320 / hop 160, 64 HTK mel filters; точные float32 window/filterbank экспортируются вместе с 1024 SentencePiece e2e pieces/types в `gigaam-mobile.bin`. Java DFT не требует стороннего FFT/JNI. Для официального русского 6,36-секундного fixture **все 25 token IDs и все 25 token emission frames совпали с pinned upstream OnnxGigaAMStreaming** на 100-ms PCM packets. Среднее абсолютное расхождение log-mel с torch FFT 0,00012, максимум 0,02104 в тихих bins; frontend не объявляется побитово идентичным. Greedy RNNT — максимум 10 symbols/frame, blank 1024, LSTM state переносится между packets. Android не исполняет удалённый Python и не вызывает SpeechRecognizer.

Model-reported token emission grid — 40 ms; это приближённые границы сегментов, `exactWordTimings=false`, искусственные word timings отсутствуют. Host публикует final по модельной пунктуации после подтверждения следующей границы слова, длительной тихой паузе либо первой границе слова примерно после 5 секунд. Все полные предложения и оставшийся partial выдаются в том же вызове; многоточия/кавычки сохраняются целыми token pieces, точки внутри 15.30 и дат не считаются концом предложения. Это границы отображения, а не новый акустический stream. При PCM gap вызывающий код обязан `reset()`: adapter отвергает непоследовательные chunks и неверную частоту до ORT.

В APK добавлено 958 734 546 bytes (stream frontend, stream step, e2e decoder/joint, mobile metadata); размеры/SHA-256 закреплены в каталоге и проверяются установщиком. Все сохранённые шесть экспериментальных графов остаются в `experiments/gigaam-v4-160`, вне Git. Android runtime: [официальный ONNX Runtime Java API](https://onnxruntime.ai/docs/get-started/with-java.html), Maven `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`. Sherpa заменён на официальный **static-link-onnxruntime 2.0.3** AAR: ARM64 `libsherpa-onnx-jni.so` не зависит от `libonnxruntime.so`, что исключает конфликт с ORT Java JNI. SHA-256 AAR `7744a3a8f08f017d59c2d8ed8d9b700345561f5abe9f4e06dc6eaef3a0b977b4`.

Desktop Java benchmark того же engine: русский fixture 6,36 s → inference 2,725 s, RTF 0,428 (2 threads); это **не Android RTF**. Запись TV 75 s локально обработана без upload: inference 32,989 s, desktop RTF 0,440. Транскрипт записи не публикуется. Android smoke `org.localcaptions.ml.GigaAmSmokeTest` проверяет partial/final/flush/reset, absolute timestamps и защиту PCM contract; opt-in `-e gigaamWavPath /app-readable/reference.wav` сохраняет только технические показатели в `noBackupFilesDir/diagnostics/gigaam-smoke.json`. Первый реальный OnePlus 15 smoke пройден: public partial/final/reset и приватный 180-секундный WAV, model load 1957 ms, inference 63807 ms, RTF 0,35448, 1139 partial updates, 38 final segments (`docs/results/oneplus-gigaam-tv180.json`). Этот запуск предшествовал bounded-ledger/publication патчу; новый candidate требует повторной проверки. Ни WAV transcript, ни phone speed не подменяются desktop результатами.

Чтобы восстановить local exports, выполнить pinned export ниже, затем `python tools/gigaam_mobile_metadata.py experiments/gigaam-v4-160`; скопировать четыре указанных графа и metadata в `app/src/main/assets/models/gigaam-v4/`, после чего `python tools/provision_models.py`. Графы не скачиваются с выдуманного URL: каталог честно указывает локальный воспроизводимый export.

## Альтернативный голосовой движок TitaNet

`TitaNetEmbedding(File(models.directory("titanet-small"), "titanet_small.onnx"))` использует тот же проверенный Sherpa extractor и реальный 192D вектор. Версия профиля `sherpa-nemo-en-small-2023`; её векторы не смешиваются с CAM++. По умолчанию выбран CAM++; переключение embedding-модели в пользовательском UI пока не предоставляется, TitaNet предназначен для технического сравнения. Обе модели прошли CPU smoke на русском fixture; это не измерение точности узнавания русских родственников. [Официальная NGC карточка TitaNet-S](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/titanet_small/1.19.0) ссылается на лицензию NeMo; текст Apache-2.0 сохранён вместе с весами.

## Воспроизводимый GigaAM-v4 spike на компьютере

Сохранены проверенные исходники и лицензия в `third_party/gigaam`, описание проверки `SOURCE_REVIEW.md`. Источник закреплён по ревизии и SHA. Инструмент импортирует проверенный локальный модуль; из Hugging Face скачиваются только веса, конфигурация и tokenizer. Python-код и PyTorch не входят в APK.

```bash
python -m venv .venv-gigaam
.venv-gigaam/bin/pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv-gigaam/bin/pip install -r tools/gigaam-requirements.txt
.venv-gigaam/bin/python tools/gigaam_spike.py inspect-source
.venv-gigaam/bin/python tools/gigaam_spike.py export --output /tmp/full-gigaam-export --context-ms 160
# inspect создаёт mobile-tensor-contract.json со всеми shapes, dtype, именами cache и checksums:
.venv-gigaam/bin/python tools/gigaam_spike.py inspect --output /tmp/full-gigaam-export
# --prefix взять из export-provenance.json (не угадывать):
.venv-gigaam/bin/python tools/gigaam_spike.py benchmark --output /tmp/full-gigaam-export --prefix rnnt_dynamic --wav fixture16k.wav --context-ms 160
```

Экспорт может потребовать несколько ГБ RAM/диска. Benchmark не пишет текст/звук; отчёт содержит длительность, число обновлений, RTF и latency. Сам по себе export/host benchmark на CPU не подтверждает Android-совместимость. Для этого проекта отдельно реализованы Java frontend, encoder caches, RNNT decoder/joiner и SentencePiece ledger, выполнена точная token/frame/text сверка и реальный OnePlus 15 smoke; подтверждающие результаты перечислены в разделе GigaAM-v4 выше. Статус и среда каждого запуска явно указаны в отчёте.

## Длительный Android benchmark

По умолчанию `EnduranceBenchmark` пропущен. Для явного запуска:

```bash
adb shell am instrument -w -e class org.localcaptions.ml.EnduranceBenchmark -e runEndurance true -e durationSeconds 30 -e benchmarkMode FULL org.localcaptions.test/androidx.test.runner.AndroidJUnitRunner
# 30 минут: durationSeconds 1800. Сравнение: benchmarkMode LITE или TEXT_ONLY.
adb shell run-as org.localcaptions cat no_backup/benchmarks/endurance-full-30.json
```

Подаётся публичный fixture по реальному времени блоками 100 мс; два независимых ограниченных буфера питают ASR и FULL/CAM++. Собираются RTF суммарных вычислений, FULL-step avg/max/p50/p95, задержка вызовов, пропуски буфера, PSS, thermal status, числа обновлений и найденных эталонных фраз. Текст, аудио и биометрия не попадают в отчёт. Качество реального микрофона/Bluetooth и DER этим тестом не измеряются.


Фактический результат GigaAM spike: экспорт всех восьми графов завершился за 29,54 с на CPU (PyTorch 2.11.0+cpu, Python 3.14.10). Потоковый ONNX host на 6,36 с эталонного русского аудио выдал 12 обновлений; полный текст обеих голов совпал с PyTorch streaming-эталоном. Измеренный desktop RTF 0,612 при 2 потоках зависит от нагрузки компьютера и не переносится на смартфон. Отчёты сохранены в `third_party/gigaam/export-reports/`.

В `experiments/gigaam-v4-160/` сохранено мобильное подмножество 966 МБ: streaming frontend/step, обе RNN-T головы, tokenizers и метаданные. Дублирующий full-context encoder исключён; исходная манифеста сохранена, рабочая ссылается только на имеющиеся streaming-графы. Этот набор отдельно повторно прошёл реальный ONNX streaming benchmark. Из него в APK включены четыре streaming/e2e графа и mobile metadata; альтернативная raw-голова и экспериментальные export-метаданные остаются вне APK. Для воспроизведения подмножества:

```bash
.venv-gigaam/bin/python tools/gigaam_spike.py mobile-subset --source /tmp/full-gigaam-export --output experiments/gigaam-v4-160
```

Для приёмки длительной совместной работы предусмотрен отдельный opt-in тест **реального `CaptionPipeline` и настоящего интерфейса `CaptionsApp`**. Он подаёт эталонный PCM вместо микрофона; все очереди, ASR, FULL, голосовые embeddings, выравнивание и обновления Compose выполняются производственным кодом. В вызываемом меню явно указан выключенный микрофон; основной экран сохраняет режим чтения. Кнопка остановки прекращает подачу и закрывает движки; она не начинает запись.

```bash
adb shell am instrument -w -e class org.localcaptions.audio.PipelineEnduranceBenchmark -e runPipelineEndurance true -e durationSeconds 30 -e benchmarkMode FULL org.localcaptions.test/androidx.test.runner.AndroidJUnitRunner
# После короткой проверки — тот же запуск с durationSeconds 1800.
adb shell run-as org.localcaptions cat no_backup/benchmarks/pipeline-ui-full-1800.json
```

Сэмплы PSS, thermal status, уровня/температуры/тока батареи и подключения питания собираются каждые 5 с. Отчёт содержит RTF производственного конвейера, ошибки, пропуски блоков, наличие fallback, количество реплик/обновлений UI и максимум PSS последней минуты относительно прогрева. Тест проверяет отсутствие ошибок, пропусков и скрытого fallback, лимит 600 реплик, продолжающиеся финальные результаты и RTF ниже 1. Для запусков от 120 с дополнительно проверяется рост PSS после прогрева не более 256 МиБ; технический допуск можно задать аргументом `memoryGrowthLimitMiB`. Это диагностический бюджет, а не утверждение об идеальном постоянстве памяти. Результат с подключённой зарядкой не считается измерением автономности. WER/DER, реальная акустика и Bluetooth проверяются отдельно.

Проверка того же мобильного Java engine на ПК без Gradle (JDK17+; `javac` должен быть установлен):

```sh
curl -L --fail https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.32.0/onnxruntime-1.32.0.jar -o /tmp/onnxruntime-1.32.0.jar
python tools/gigaam_java_smoke.py \
  --model-dir experiments/gigaam-v4-160 --wav /path/to/mono16k.wav \
  --ort-jar /tmp/onnxruntime-1.32.0.jar --report /tmp/gigaam-java.json \
  --compare-upstream --ack-prefix
```

JAR SHA-256 закреплён в tool; `--compare-upstream` требует окружение `tools/gigaam-requirements.txt` и сравнивает SHA всех token IDs и emission frames с локальным проверенным upstream. Текст не выводится и не сохраняется. Показатели в отчёте помечаются `target=desktopCPU, androidValidated=false`.


Проверка bounded ledger на реальной локальной TV-записи 75 секунд: все 342 token IDs, все emission frames и SHA полного UTF-8 текста совпали с pinned upstream при удалении подтверждённого префикса после каждого packet. Максимум оставалось 5 tokens. Для public fixture максимум 7 tokens, те же 25 IDs/frames/text. Технический отчёт public fixture хранится в `third_party/gigaam/export-reports/java-bounded-ledger-parity.json`; private recording/report остаются в gitignored `artifacts/diagnostics`.
