# GigaAM-v4: настоящий экспорт для мобильного spike

Это streaming-подмножество официального GigaAM-v4 RNN-T, экспортированное проверенным исходником ревизии `180301a192bb45bc2b2ca122e0d4aab24ffe7a96`. Общий размер около 966 МБ. Файлы не включены в APK; большие ONNX исключены из git и восстанавливаются инструментом экспорта.

Сохранены два streaming-графа (frontend/encoder step), raw/e2e RNN-T decoder+joint, оба tokenizer и конфигурация. Из рабочей streaming-манифеста удалены ссылки на дублирующий full-context encoder и whole-file advance; исходная манифеста сохранена отдельно. Веса и stateful streaming graphs не менялись. SHA всех сохранённых файлов — `mobile-subset.json`.

Реальный тест на Linux CPU дал 12 промежуточных обновлений за 6,36 с публичного fixture. Выходы обеих голов точно совпали с PyTorch streaming-эталоном; обе ожидаемые части контрольной фразы обнаружены. Метрики — `desktop-benchmark.json`; контракт tensors/caches — `mobile-tensor-contract.json`. Это не Android benchmark и не доказательство скорости на телефоне.

Android-адаптер GigaAM ещё не реализован: требуются frontend/log-mel, управление 59 входами encoder/state, RNN-T decoder/joint loop и декодирование SentencePiece. Рабочий APK использует T-one. Инструкции: `docs/models.md`, инструмент `tools/gigaam_spike.py`.
