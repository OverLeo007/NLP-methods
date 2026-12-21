# Практические работы на Java

Из корня репозитория перейдите в каталог проекта командой `cd java`.
Для `semantic-analyzer` нужен **JDK 25 для x86-64**. Сборка поддерживает Windows,
Linux и macOS с архитектурой JVM `amd64` или `x86_64`. Нативная сборка для ARM64
не поддерживается.

В терминале, в котором будете собирать и запускать приложение, проверьте версии.

```text
java --version
javac -version
```

Обе команды должны показывать версию 25. Если установлено несколько JDK,
поставьте каталог `bin` нужного JDK первым в `PATH`. Если задана переменная
`JAVA_HOME`, она должна указывать на корень того же JDK. После изменения
системных переменных заново откройте терминал или перезапустите IDE.

Gradle Wrapper входит в проект. При первой сборке нужен интернет для загрузки
Gradle и зависимостей. При смене ОС соберите приложение заново, поскольку
JAR включает нативные библиотеки для платформы сборки.

## Сборка и проверки

Windows CMD:

```bat
gradlew.bat build spotlessCheck
```

В PowerShell используйте `./gradlew.bat`, в Linux/macOS — `sh ./gradlew`.
Зависимости и версии задаются общим каталогом `gradle/libs.versions.toml`.

## Запуск

Работы №3–6 используют общее CLI-приложение `semantic-analyzer`.
Соберите модуль, затем передайте раннеру его имя и аргументы приложения:

```bat
run-lab.cmd semantic-analyzer --help
```

В PowerShell используйте `./run-lab.cmd`, в Linux/macOS — `sh ./run-lab.sh`.

JAR ищется относительно скрипта в `<модуль>/build/libs/`; там должен быть ровно
один исполняемый JAR. При нескольких версиях выполните `clean` и пересоберите модуль.
Пути данных и результатов отсчитываются от текущей папки терминала.

Для прямого запуска вместо раннера (в Windows консоль должна использовать UTF-8):

```sh
java "-Dfile.encoding=UTF-8" "-Dstdout.encoding=UTF-8" "-Dstderr.encoding=UTF-8" --enable-native-access=ALL-UNNAMED --sun-misc-unsafe-memory-access=allow -jar semantic-analyzer/build/libs/semantic-analyzer-0.1.0.jar --help
```

Имя JAR и аргументы заменяются на нужное приложение. Параметры JVM, например
`-Xmx4g`, указываются перед `-jar`.

## Работы

- [Семантический анализатор](semantic-analyzer/README.md): сборка, развёртывание,
  команды, форматы данных и примеры.
- №3: [инструкция (легаси)](laba3/README.md), [отчёт](laba3/Laba3.md).
- №4: [инструкция](semantic-analyzer/README.md), [отчёт](laba4/Laba4.md).
- №5: [инструкция](semantic-analyzer/README.md), [отчёт](laba5/Laba5.md).
- №6: [диалог по коллекции документов](laba6/README.md).
