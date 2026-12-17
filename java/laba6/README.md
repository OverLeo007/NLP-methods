# Диалог по коллекции документов

Команда `chat` отвечает на вопросы по локальной коллекции. Для первого запуска
подготовьте движок, веса Qwen и индекс документов. Если всё уже установлено,
перейдите к [запуску чата](#запуск-чата).

[Отчёт и результаты экспериментов](Laba6.md) · [Все лабораторные работы](../../readme.md)

## Подготовка движка и индекса

Возьмите из исходников весь каталог `java/`, включая `gradle/wrapper/` и
`build-logic/`. Перейдите в `java/` и [проверьте JDK 25 для x86-64](../README.md).
Все пути ниже указаны относительно этого каталога. Для первой сборки, загрузки
движка, весов и документации Spring нужен интернет.

Основные команды приведены для PowerShell в Windows. В Linux замените
`./gradlew.bat` на `sh ./gradlew`, а `./run-lab.cmd` на `sh ./run-lab.sh`.
У скриптов `gradlew` и `run-lab.sh` должны быть окончания строк LF. В параметре
`--llama-server` указывайте путь к исполняемому файлу для своей ОС.

Скачайте [сборку llama.cpp b12823](https://github.com/ggml-org/llama.cpp/releases/tag/b12823)
для своей платформы. Для работы на CPU видеокарта не требуется.

**Windows x64.** Распакуйте выбранный архив целиком. Файл `llama-server.exe`
и библиотеки DLL должны лежать непосредственно в указанном каталоге.

| Устройство | Архив | Каталог в `java/` |
| --- | --- | --- |
| CPU | `llama-b12823-bin-win-cpu-x64.zip` | `laba6/artifacts/llama-b12823/` |
| GPU с поддержкой Vulkan | `llama-b12823-bin-win-vulkan-x64.zip` | `laba6/artifacts/llama-b12823-vulkan/` |

**Ubuntu x86-64, CPU.** Поместите `llama-b12823-bin-ubuntu-x64.tar.gz` в `java/`.
Распакуйте архив и проверьте, запускается ли движок.

```sh
mkdir -p laba6/artifacts
tar -xzf llama-b12823-bin-ubuntu-x64.tar.gz -C laba6/artifacts
./laba6/artifacts/llama-b12823/llama-server --version
```

При ошибке загрузки `libgomp.so.1` установите пакет [libgomp1](https://packages.ubuntu.com/noble-updates/libgomp1)
и повторите проверку.

```sh
sudo apt-get update
sudo apt-get install libgomp1
```

### Загрузка Qwen для RAG

Соберите приложение на той машине, где будете запускать чат.

```powershell
./gradlew.bat :semantic-analyzer:build
```

Если у вас уже есть файл `qwen2.5-3b-instruct-q4_k_m.gguf`, поместите его в
`laba6/artifacts/models/` или укажите его каталог через `chat --qwen-dir`.
При запуске чат проверит размер и SHA-256 файла. Повторная загрузка не нужна.

Если файла нет, загрузите [веса Qwen2.5-3B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/cc1e68eea5f05f88f41a6de1fc73110178f23715/qwen2.5-3b-instruct-q4_k_m.gguf).
Для самих весов потребуется около 2,1 ГБ на диске.

```powershell
./run-lab.cmd semantic-analyzer prepare-qwen --verbose
```

По умолчанию `prepare-qwen` сохраняет GGUF в `laba6/artifacts/models/`.
Для другого каталога добавьте `--dir`. Если загрузка прервалась, повторите команду.
Если существующий GGUF не прошёл проверку, сначала переместите его в другой каталог.

### Подготовка корпуса Spring

Если у вас уже есть индекс Word2Vec, [скопируйте его каталог целиком](../semantic-analyzer/README.md#вывод-и-перенос-модели)
и передайте путь в `chat --model`. Для [своей коллекции](#как-заменить-коллекцию)
или [примера с экскурсиями](#пример-диалога) подготовку Spring можно пропустить.

Чтобы создать индекс с нуля, загрузите страницы из [списка URL](spring-urls.txt)
и обучите Word2Vec на полученном файле `spring-chunks.jsonl`.

```powershell
./run-lab.cmd semantic-analyzer prepare
./run-lab.cmd semantic-analyzer train --algorithm word2vec --input laba6/artifacts/spring-chunks.jsonl --output laba6/artifacts/spring-w2v --dimensions 32 --epochs 5 --min-count 1 --seed 42 --workers 1
```

## Запуск чата

С готовыми весами и индексом чат работает без интернета. Параметр `--model`
задаёт каталог поискового индекса, а `--qwen-dir` – каталог весов Qwen.
Если `llama-server` доступен через `PATH`, параметр `--llama-server` можно опустить.

### Запуск на CPU

В PowerShell на Windows выполните следующую команду.

```powershell
./run-lab.cmd semantic-analyzer chat --model laba6/artifacts/spring-w2v --llama-server ./laba6/artifacts/llama-b12823/llama-server.exe
```

В Ubuntu используйте исполняемый файл без расширения `.exe`.

```sh
sh ./run-lab.sh semantic-analyzer chat --model laba6/artifacts/spring-w2v --llama-server ./laba6/artifacts/llama-b12823/llama-server
```

При ошибке `unable to allocate CPU_REPACK buffer` освободите оперативную память
и повторите запуск. Если после сборки остался фоновый процесс Gradle, его можно
остановить командой `./gradlew.bat --stop` в Windows или `sh ./gradlew --stop` в Linux.

### Запуск на GPU через Vulkan

Для запуска нужен драйвер с поддержкой Vulkan. Посмотрите список устройств.

```powershell
./laba6/artifacts/llama-b12823-vulkan/llama-server.exe --list-devices
```

Скопируйте идентификатор перед двоеточием в строке своей видеокарты.
Подставьте его вместо `Vulkan0` в примере. Если видеокарты в списке нет,
распакуйте сборку для CPU и выполните [команду запуска на CPU](#запуск-на-cpu).

```powershell
./run-lab.cmd semantic-analyzer chat --device Vulkan0 --model laba6/artifacts/spring-w2v --llama-server ./laba6/artifacts/llama-b12823-vulkan/llama-server.exe
```

Чтобы проверить выбор устройства, добавьте `--verbose` и найдите в журнале
`using device` и `offloaded`. Эти строки показывают устройство и число слоёв на GPU.
При ошибке `ErrorOutOfDeviceMemory` освободите память или запустите чат на CPU.

[Время ответа на CPU и GPU](Laba6.md#31-контрольный-запуск-на-cpu) и
[задержка при потоковом выводе](Laba6.md#33-потоковая-выдача-в-терминале)
приведены в разделах 3.1–3.3 отчёта.

### Управление диалогом

Введите вопрос после метки `Вы ›`. Пока идёт обработка, видно `Бот › Думаю...`.
Ответ появляется по частям. Под ним чат выводит ссылки на документы или ID строк
CSV. Метка `Чат ›` обозначает служебные сообщения.

| Действие | Что ввести |
| --- | --- |
| Уточнить вопрос | Напишите следующую реплику в том же сеансе. |
| Заменить условие | Укажите прежнее условие и его замену. |
| Снять условие после сообщения об отсутствии сведений | Начните строку со слова «Неважно» и продолжите вопрос в той же строке. |
| Начать новый диалог без перезапуска модели | `/reset` или «отбой» отдельной строкой. |
| Завершить чат и остановить движок | `/exit` |

Для отключения цвета задайте переменную окружения `NO_COLOR`. При чтении
из конвейера чат выводит реплики без цвета. При перенаправлении ввода или вывода,
с `--verbose` или `--compare-template` индикатор ожидания остаётся отдельной
строкой в `stderr`.

### Поиск по истории диалога

Для диагностики запустите `chat` с флагом `--verbose`. В журнале найдите
`Вопрос с учётом условий` и `Поисковый запрос`. Чтобы посмотреть документы
по этому запросу, передайте его в [`search --hybrid`](#гибридный-поиск)
с теми же `--model` и `--algorithm`.

По умолчанию чат определяет язык поиска по документам. Чтобы задать его явно,
укажите `--query-language`, например `--query-language fr`.
[Пример сохранения условий в диалоге](Laba6.md#36-диалог-с-уточнениями-о-резервных-копиях).

### Проверка на примере bodyToFlux

Запустите чат с индексом Spring и введите две строки подряд.

```text
stream decoded objects TEXT_EVENT_STREAM bodyToFlux Quote
А какой тип указать в accept?
```

Сверьте ответ с документом по ссылке. Для других сценариев используйте реплики
из [диалога о потоке событий](Laba6.md#37-переход-от-одного-объекта-к-потоку-событий)
или [проверки источников и отмены условия](Laba6.md#38-проверка-источников-и-отмена-условия).
Между сценариями введите `/reset`.

## Пример диалога

Для запуска без документации Spring используйте [учебный CSV об экскурсиях](examples/excursions.csv).
После подготовки движка и весов выполните команды для CPU.

```powershell
./run-lab.cmd semantic-analyzer train --algorithm word2vec --input laba6/examples/excursions.csv --output laba6/artifacts/excursions-w2v --dimensions 32 --min-count 1 --seed 42 --epochs 5 --workers 1
./run-lab.cmd semantic-analyzer chat --model laba6/artifacts/excursions-w2v --llama-server ./laba6/artifacts/llama-b12823/llama-server.exe
```

Введите первую строку и дождитесь ответа. Продолжайте диалог по одной строке.

```text
Что планетарий показывает школьникам под куполом?
Сколько длится экскурсия?
А сколько стоит билет?
/reset
С кем знакомит океанариум?
А сколько времени?
/exit
```

## Как заменить коллекцию

Для готового CSV, JSONL или каталога TXT передайте путь в `train --input`.
В CSV нужны столбцы `id,text` в UTF-8. Используйте минимум два разных документа.
[Форматы и ограничения](../semantic-analyzer/README.md#входные-данные).

Для каждой коллекции задайте новый каталог в `train --output` и передайте его
в `chat --model`. Веса Qwen можно использовать повторно. Например, для
[тарифов доставки](examples/delivery.csv) выполните следующие команды.

```powershell
./run-lab.cmd semantic-analyzer train --algorithm word2vec --input laba6/examples/delivery.csv --output laba6/artifacts/delivery-w2v --dimensions 32 --epochs 5 --min-count 1 --seed 42 --workers 1
./run-lab.cmd semantic-analyzer chat --verbose --model laba6/artifacts/delivery-w2v --llama-server ./laba6/artifacts/llama-b12823/llama-server.exe
```

Введите «Сколько стоит доставка посылки в Казань курьером?», затем «А если забрать
в пункте выдачи?» и «А в Самаре?». Если чат попросит уточнить замену, укажите её
явно, например «Самовывоз в пункте выдачи вместо курьера».

### Пример CSV на другом языке

Создайте файл `java/horaires.csv` в UTF-8.

```csv
id,text
train-ab,Le train AB-17 part de Lyon à neuf heures. Il arrive à Dijon à onze heures.
train-cd,Le train CD-24 part de Lille à dix heures. Il arrive à Paris à midi.
train-ef,Le train EF-31 part de Nice à sept heures. Il arrive à Marseille à dix heures.
```

```powershell
./run-lab.cmd semantic-analyzer train --algorithm word2vec --input horaires.csv --output laba6/artifacts/horaires-w2v --dimensions 16 --epochs 3 --min-count 1 --seed 42 --workers 1
./run-lab.cmd semantic-analyzer chat --verbose --query-language fr --model laba6/artifacts/horaires-w2v --llama-server ./laba6/artifacts/llama-b12823/llama-server.exe
```

Спросите «Из какого города отправляется поезд AB-17?» и «Куда он прибывает?».
Чтобы включить автоматическое определение языка, уберите `--query-language fr`.

### Фрагменты для поиска

Для страниц AsciiDoc передайте в `prepare --input` список URL или ZIP со страницами
и `manifest.json`. В списке укажите по одному HTTP(S) URL на строку в UTF-8.
Пустые строки и строки с `#` в начале пропускаются. Для страниц подойдут ссылки
на `.adoc` в GitHub или прямые ссылки на файлы `text/plain` размером до 16 МиБ.

Для подготовки без сети укажите путь к сохранённому архиву.

```powershell
./run-lab.cmd semantic-analyzer prepare --input laba6/artifacts/spring-docs.zip --output laba6/artifacts/spring-chunks.jsonl
```

В выходном JSONL поле `_id` указывает на начало фрагмента, `source` – на раздел,
`title` содержит путь по заголовкам, `text` – текст для поиска. Параметр `--max-chars`
задаёт целевую длину фрагмента в символах. По умолчанию это 1600 символов.
Абзац или пример кода с пояснением может быть длиннее. Передайте полученный
JSONL в `train --input`, как в [примере Spring](#подготовка-корпуса-spring).

## Гибридный поиск

Для поиска по [индексу Spring](#подготовка-корпуса-spring) без запуска Qwen выполните
`search`. Замените текст в `--query` своим запросом на языке документов.

```powershell
./run-lab.cmd semantic-analyzer search --hybrid --algorithm word2vec --model laba6/artifacts/spring-w2v --query "stream decoded objects TEXT_EVENT_STREAM bodyToFlux Quote" --top 5
```

Параметр `--top` ограничивает число результатов. В JSON поля `ranking.semanticRank`
и `ranking.bm25Rank` показывают позиции фрагмента в каждом списке.
Для векторного поиска уберите `--hybrid`.

### Как сравнить поисковые модели

Обучите LSTM на том же JSONL, что и Word2Vec. Для отдельного запроса используйте
`search` с каталогом LSTM и параметром `--algorithm lstm`.

```powershell
./run-lab.cmd semantic-analyzer train --algorithm lstm --input laba6/artifacts/spring-chunks.jsonl --output laba6/artifacts/spring-lstm --dimensions 16 --embedding-dimensions 16 --max-length 32 --epochs 2 --batch-size 8 --min-count 1 --seed 42 --workers 1
./run-lab.cmd semantic-analyzer search --hybrid --algorithm lstm --model laba6/artifacts/spring-lstm --query "stream decoded objects TEXT_EVENT_STREAM bodyToFlux Quote" --top 5
```

Для оценки по [готовой разметке](evaluation/spring-http.json) нужны собранный JAR
и Python 3.9 или новее. Запустите [скрипт оценки](evaluation/evaluate.py)
для обеих моделей с `--split selection`.

```powershell
python -X utf8 laba6/evaluation/evaluate.py --questions laba6/evaluation/spring-http.json --split selection --algorithm word2vec --model laba6/artifacts/spring-w2v --output laba6/artifacts/selection-w2v.json
python -X utf8 laba6/evaluation/evaluate.py --questions laba6/evaluation/spring-http.json --split selection --algorithm lstm --model laba6/artifacts/spring-lstm --output laba6/artifacts/selection-lstm.json
```

Для проверки на отложенной группе укажите `--split holdout`. Ниже приведена
команда для Word2Vec. Для LSTM замените `--algorithm`, `--model` и имя файла
в `--output`.

```powershell
python -X utf8 laba6/evaluation/evaluate.py --questions laba6/evaluation/spring-http.json --split holdout --algorithm word2vec --model laba6/artifacts/spring-w2v --output laba6/artifacts/holdout-w2v.json
```

В выходном JSON смотрите `top5` и `fact_ranks` для каждого вопроса.
Для своей коллекции передайте файл разметки через `--questions` и укажите
в `facts[].sources` идентификаторы документов из индекса.
[Методика и результаты оценки поиска](Laba6.md#35-оценка-поиска-на-20-вопросах-по-spring).

## Сравнение с шаблоном из работы №5

Добавьте `--compare-template` к любой команде `chat`, в том числе при запуске
[на своей коллекции](#как-заменить-коллекцию). Оба генератора получат одну
и ту же выдачу поиска.

| Генератор | Как формируется ответ | Где смотреть |
| --- | --- | --- |
| Шаблон из работы №5 | Вставляет в готовую фразу запрос, источник и цитату из первого результата | `stderr`, строка `Шаблон` под списком ID |
| Qwen | Выбирает подтверждающие строки из первых пяти результатов и формулирует ответ по ним | `stdout`, ответ и ссылки под ним |

В примерах ниже используется CPU. Для работы на GPU укажите движок и
идентификатор устройства из [инструкции для Vulkan](#запуск-на-gpu-через-vulkan).

```powershell
./run-lab.cmd semantic-analyzer chat --compare-template --model laba6/artifacts/spring-w2v --llama-server ./laba6/artifacts/llama-b12823/llama-server.exe
```

Введите вопрос из [раздела 3.1 отчёта](Laba6.md#31-контрольный-запуск-на-cpu).
Чтобы запустить шаблон отдельно на [индексе экскурсий](#пример-диалога),
используйте `generate --hybrid`.

```powershell
./run-lab.cmd semantic-analyzer generate --hybrid --algorithm word2vec --model laba6/artifacts/excursions-w2v --query "Что планетарий показывает школьникам под куполом?"
```

### Замена пользовательского CSV на примере Jenkins

Обучите отдельный индекс для каждого файла с настройками Jenkins
([2.555.1](examples/jenkins-2.555.1.csv) и [2.570](examples/jenkins-2.570.csv)).

```powershell
foreach ($jenkinsVersion in '2.555.1', '2.570') {
    ./run-lab.cmd semantic-analyzer train --algorithm word2vec --input "laba6/examples/jenkins-$jenkinsVersion.csv" --output "laba6/artifacts/jenkins-$jenkinsVersion-w2v" --dimensions 32 --epochs 5 --min-count 1 --seed 42 --workers 1
}
```

Запустите чат для первой версии. Чтобы перейти ко второй, введите `/exit`,
замените значение `$jenkinsVersion` на `'2.570'` и повторите блок запуска.

```powershell
$jenkinsVersion = '2.555.1'
./run-lab.cmd semantic-analyzer chat --compare-template --model "laba6/artifacts/jenkins-$jenkinsVersion-w2v" --llama-server ./laba6/artifacts/llama-b12823/llama-server.exe
```

В каждом сеансе введите «Какой лимит истории сборок у pull request?».
В сеансе 2.570 задайте уточнение «А у обычной ветки?».
Для каждой реплики найдите в CSV строки по ID из ответов обоих генераторов.
Сверьте лимит для нужной ветки в обоих ответах с правилом из файла.

Чтобы передать шаблону только уточнение, выполните отдельную команду.

```powershell
./run-lab.cmd semantic-analyzer generate --hybrid --model laba6/artifacts/jenkins-2.570-w2v --query "А у обычной ветки?"
```

[Сравнение ответов на документации Spring и данных Jenkins](Laba6.md#34-сравнение-qwen-с-шаблоном-по-одной-выдаче).

### Пользовательский CSV из работы №5

Создайте CSV из шести строк о Java, PostgreSQL и Docker и обучите LSTM в режиме `--seq2seq`
по [инструкции для пользовательских данных](../semantic-analyzer/README.md#пользовательские-данные).
Запустите обе команды с полученной моделью. В диалоге введите тот же запрос `Docker контейнер`.

```powershell
./run-lab.cmd semantic-analyzer generate --hybrid --algorithm lstm --model semantic-analyzer/artifacts/custom-lstm --query "Docker контейнер"
./run-lab.cmd semantic-analyzer chat --algorithm lstm --query-language ru --model semantic-analyzer/artifacts/custom-lstm --llama-server ./laba6/artifacts/llama-b12823/llama-server.exe
```
