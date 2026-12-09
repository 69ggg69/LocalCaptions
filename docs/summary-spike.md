# Проверка локального semantic summary

Рабочая реализация в APK сейчас — `RussianExtractiveSummarizer`, то есть выбор ключевых реплик с датой/временем и защищённым хранением. Это честно помечено «Ключевые реплики». Генеративная LLM в APK **не добавлена**: проверенные небольшие модели допустили фактические ошибки уже на коротких русских диалогах.

## Что действительно проверено

На компьютере выполнен настоящий inference двух закреплённых GGUF-моделей, без сети и без телефонных записей:

| Модель | Файл | Context | Peak child RSS на ПК | Время на короткий fixture | Результат |
|---|---:|---:|---:|---:|---|
| Qwen2.5 1.5B Instruct Q4_K_M | 1 117 320 736 bytes | 4096 tokens | до 1897,38 MiB | 15,1–19,1 s | Фактические ошибки / существенные пропуски |
| Qwen3 1.7B Q4_K_M, greedy baseline | 1 282 439 264 bytes | 4096 tokens | до 2406,88 MiB | 17,2–21,7 s | Фактические ошибки / существенные пропуски |
| Qwen3 1.7B, рекомендованный non-thinking sampling | тот же файл | 4096 tokens | 2401,62 MiB | 10,97 s, один контрольный случай | Фактические ошибки сохранились |

Это исследовательские показатели общего desktop CPU, а не Android benchmark. Использованы четыре потока, максимум 512 выходных tokens, фиксированный seed. RSS отражает максимум `RUSAGE_CHILDREN` с начала процесса инструмента; для последовательных случаев поле отчёта явно называется `peakChildRssMiBMaxSoFar`. Телефон и APK этим spike не изменялись. Android inference LLM не запускался.

Исходные диалоги — специально написанные синтетические данные в `tools/fixtures/summary-ru.json`. Три случая проверяют будущие действия, отрицания/неутверждённый бюджет и вопросы без известного ответа. Результаты и ручной разбор:

- `docs/results/summary-qwen25-desktop.json` — три случая.
- `docs/results/summary-qwen3-desktop-greedy.json` — те же три случая.
- `docs/results/summary-qwen3-desktop-recommended.json` — повтор сложного случая с рекомендованным sampling.
- `docs/results/summary-runtime-feasibility.json` — версии, SHA и проверенные ELF-зависимости.

Обе модели заменили будущее «я забронирую гостиницу завтра» на уже выполненную бронь. Qwen3 с рекомендованными `temperature=0.7, top_p=0.8, top_k=20, min_p=0` сохранил эту ошибку и приписал проверку цен Борису вместо Ани. Все контрольные слова в этом ответе присутствовали: совпадение имён/чисел само по себе **не** доказывает правильность саммари. Для tiny-модели JSON grammar гарантирует структуру, но не достоверность содержания.

[Официальная карточка Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) рекомендует указанные non-thinking параметры; поэтому после greedy baseline выполнен отдельный контрольный запуск с ними. [GGUF от ggml-org](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/tree/daeb8e2d528a760970442092f6bf1e55c3b659eb) и [официальный Qwen2.5 GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) закреплены по ревизии и SHA в отчёте. Дальнейшие модели для этого spike не скачиваются.

## Runtime и Android feasibility

Проверен официальный [llama.cpp b13081](https://github.com/ggml-org/llama.cpp/releases/tag/b13081): CPU Linux runtime действительно загрузил модели и сгенерировал ответы. Android ARM64 архив скачан, его SHA совпал с GitHub release digest, ELF-зависимости просмотрены.

`llama-cli` этой версии запускает встроенный сервер и требует свободного TCP-порта. Для приложения без INTERNET permission нужен другой официальный executable — **llama-completion**, у которого нет зависимости от server/mtmd. Его ARM64 набор с семью CPU backends содержит 13 файлов, 195 656 624 bytes; зависимости — свои libllama/libggml и системные libc/libm/libdl, без libc++_shared. Будущий вариант с ProcessBuilder и executable в извлечённом nativeLibraryDir не требует JNI-обёртки, но Android execution/SELinux/упаковка ещё не проверены и не объявляются готовыми.

Проверенные desktop флаги: `--offline --log-verbosity 0 --no-display-prompt --simple-io --no-conversation -f /dev/stdin`. Prompt передаётся по stdin и не пишется в файл/argv. Stdout находится только в памяти процесса инструмента; сохранены только ответы на синтетические fixtures. **Не использовать `--log-disable`:** в llama-completion генерация сама идёт через generic LOG, поэтому этот флаг выключает и результат. В рабочих тестах stderr был пустым. [Официальный completion source](https://github.com/ggml-org/llama.cpp/blob/b13081/tools/completion/completion.cpp) подтверждает этот путь вывода.

## Воспроизведение

Нужны уже скачанные и проверенные runtime/model файлы. Tool не загружает ничего сам:

```sh
python tools/summary_spike.py \
  --runtime /path/to/llama-completion \
  --model /path/to/Qwen3-1.7B-Q4_K_M.gguf \
  --model-kind qwen3-1.7b \
  --report /tmp/summary-qwen3.json
```

Для greedy baseline добавить `--temperature 0`. Для короткого контрольного запуска — `--case plans_are_not_completed_actions`. Инструмент проверяет SHA модели, использует только встроенные синтетические fixtures и явно маркирует `androidValidated=false`. Автоматические anchors/regex помогают найти некоторые ошибки, но итоговый factual review выполняется по исходным репликам. Ни одна LLM-модель этим spike не принята для пользовательского саммари.
