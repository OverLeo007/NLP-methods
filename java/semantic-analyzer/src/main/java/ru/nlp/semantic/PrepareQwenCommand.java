package ru.nlp.semantic;

import java.io.IOException;
import java.nio.file.Path;
import java.util.concurrent.Callable;

import org.springframework.stereotype.Component;

import ru.nlp.semantic.generation.qwen.QwenModelFile;

import picocli.CommandLine.Command;
import picocli.CommandLine.Model.CommandSpec;
import picocli.CommandLine.Option;
import picocli.CommandLine.ParentCommand;
import picocli.CommandLine.Spec;

/** Подготавливает GGUF для локального запуска Qwen. */
@Component
@Command(
        name = "prepare-qwen",
        mixinStandardHelpOptions = true,
        showDefaultValues = true,
        description = "Проверить Qwen2.5-3B-Instruct Q4_K_M и скачать файл, если его нет."
)
public class PrepareQwenCommand implements Callable<Integer> {

    @Option(names = "--dir", defaultValue = "laba6/artifacts/models", description = "Каталог файлов GGUF.")
    private Path directory;

    @ParentCommand
    private SemanticAnalyzerCommand parent;

    @Spec
    private CommandSpec specification;

    /** Выводит путь к проверенной модели, с --verbose показывает ход загрузки. */
    @Override
    public Integer call() throws IOException {
        var cli = specification.commandLine();
        Path file = QwenModelFile.QWEN_3B.prepare(directory, message -> {
            if (parent.isVerbose()) {
                cli.getErr().println(message);
            }
        });
        cli.getOut().println(file);

        return 0;
    }
}
