package ru.nlp.semantic;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.concurrent.Callable;

import org.springframework.stereotype.Component;

import ru.nlp.semantic.corpus.docs.SpringChunkCorpus;
import ru.nlp.semantic.corpus.docs.SpringDocsDownloader;

import lombok.RequiredArgsConstructor;
import picocli.CommandLine.Command;
import picocli.CommandLine.Model.CommandSpec;
import picocli.CommandLine.Option;
import picocli.CommandLine.Spec;

/** Готовит поисковый корпус из списка URL или ранее сохранённого снимка AsciiDoc. */
@Component
@RequiredArgsConstructor
@Command(
        name = "prepare",
        mixinStandardHelpOptions = true,
        showDefaultValues = true,
        description = "Загрузить AsciiDoc по списку URL и подготовить JSONL для train."
)
public class PrepareCommand implements Callable<Integer> {

    private final SpringDocsDownloader downloader;

    private final SpringChunkCorpus corpus;

    @Spec
    private CommandSpec specification;

    @Option(
            names = {"--input", "--urls"},
            defaultValue = "laba6/spring-urls.txt",
            description = "Список URL в UTF-8 (по одному на строку) или готовый снимок .zip."
    )
    private Path input;

    @Option(
            names = "--output",
            defaultValue = "laba6/artifacts/spring-chunks.jsonl",
            description = "Выходной корпус JSONL."
    )
    private Path output;

    @Option(names = "--max-chars", defaultValue = "1600", description = "Целевой размер фрагмента в символах.")
    private int target;

    /** Загружает исходники при работе со списком URL и публикует готовый корпус. */
    @Override
    public Integer call() throws IOException, InterruptedException {
        if (target <= 0) {
            throw new IOException("--max-chars должен быть положительным.");
        }

        if (Files.exists(output) && Files.isSameFile(input, output)) {
            throw new IOException("Входной файл и выходной JSONL должны различаться.");
        }
        int count;

        if (input.toString().toLowerCase(Locale.ROOT).endsWith(".zip")) {
            count = corpus.prepare(input, output, target);
        } else {
            Path snapshot = Files.createTempFile("spring-docs-", ".zip");

            try {
                downloader.download(input, snapshot);
                count = corpus.prepare(snapshot, output, target);
            } finally {
                Files.deleteIfExists(snapshot);
            }
        }
        specification.commandLine().getOut().printf("Фрагментов: %d. Корпус: %s%n", count, output);

        return 0;
    }
}
