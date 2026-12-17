package ru.nlp.semantic;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.concurrent.Callable;
import java.util.function.Function;
import java.util.stream.Collectors;

import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.exception.InvalidInputException;
import ru.nlp.semantic.generation.TemplateGenerator;
import ru.nlp.semantic.generation.qwen.QwenModelFile;
import ru.nlp.semantic.generation.qwen.QwenServer;
import ru.nlp.semantic.model.Algorithm;
import ru.nlp.semantic.model.BackendRegistry;
import ru.nlp.semantic.search.SearchSession;

import lombok.RequiredArgsConstructor;
import picocli.CommandLine.Command;
import picocli.CommandLine.Model.CommandSpec;
import picocli.CommandLine.Option;
import picocli.CommandLine.ParentCommand;
import picocli.CommandLine.Spec;

/** Консольный диалог по документам сохранённой поисковой модели. */
@Component
@Command(
        name = "chat",
        mixinStandardHelpOptions = true,
        showDefaultValues = true,
        description = "Задать вопросы к документам. /reset — новый диалог, /exit — выход."
)
@RequiredArgsConstructor
public class ChatCommand implements Callable<Integer> {

    private static final int TOP_FRAGMENTS = 5;

    private final BackendRegistry backends;

    private final ObjectMapper json;

    @ParentCommand
    private SemanticAnalyzerCommand parent;

    @Spec
    private CommandSpec specification;

    @Option(names = "--model", required = true, description = "Каталог сохранённой модели.")
    private Path model;

    @Option(names = "--algorithm", defaultValue = "word2vec", description = "Алгоритм: ${COMPLETION-CANDIDATES}.")
    private Algorithm algorithm;

    @Option(
            names = "--query-language",
            paramLabel = "LANG",
            description = "Язык поиска. По умолчанию Qwen определяет его по корпусу."
    )
    private String queryLanguage;

    @Option(names = "--compare-template", description = "Показать порядок фрагментов и ответ шаблона по той же выдаче.")
    private boolean compareTemplate;

    @Option(
            names = "--qwen-dir",
            defaultValue = "laba6/artifacts/models",
            description = "Каталог подготовленного GGUF."
    )
    private Path qwenDirectory;

    @Option(
            names = "--llama-server",
            defaultValue = "llama-server",
            description = "Исполняемый файл llama.cpp с поддержкой выбранного устройства."
    )
    private String executable;

    @Option(
            names = "--device",
            defaultValue = "none",
            description = "Устройство Qwen из llama-server --list-devices. none — запуск на CPU."
    )
    private String device;

    /** Загружает модель один раз и обрабатывает строки UTF-8 до /exit или конца ввода. */
    @Override
    public Integer call() throws Exception {
        var search = backends.require(algorithm).open(model).withBm25();
        var error = specification.commandLine().getErr();
        error.println("Проверка весов и запуск Qwen на " + ("none".equals(device) ? "CPU" : device) + "…");
        var weights = QwenModelFile.QWEN_3B.requireLocal(qwenDirectory);

        try (var generator = QwenServer.start(executable, weights, json, parent.isVerbose(), device)) {
            chat(search, generator);
        }

        return 0;
    }

    private void chat(SearchSession search, QwenServer generator) throws IOException, InterruptedException {
        var documents = search.documents().stream().collect(Collectors.toMap(Document::id, Function.identity()));
        var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        var error = specification.commandLine().getErr();
        var terminal = ChatTerminal.system(specification.commandLine().getOut(), error);
        String language = queryLanguage == null ? "" : queryLanguage.strip();
        var history = new ChatHistory();
        String line;
        terminal.notice("Введите вопрос. /reset — новый диалог, /exit — выход.");

        while ((line = terminal.readLine(input)) != null) {
            String inputLine = line.strip();

            if (inputLine.equalsIgnoreCase("/exit")) {
                break;
            }

            if (inputLine.isEmpty()) {
                continue;
            }
            String question = history.prepareQuestion(inputLine);

            if (question.isEmpty()) {
                terminal.notice("История очищена. Задайте новый вопрос.");
                continue;
            }

            if (documents.isEmpty()) {
                terminal.notice("Документ не найден.");
                continue;
            }

            try (var reply = terminal.beginReply(parent.isVerbose() || compareTemplate)) {
                if (language.isEmpty()) {
                    language = generator.detectLanguage(search.documents());
                }
                String update = generator.searchQuery(question, "en");
                String activeRequest = history.revise(update, generator::reviseQuestion);

                if (activeRequest.isEmpty()) {
                    reply.print(
                            history.awaitingClarification()
                                    ? "Какое условие заменить и чем? Для нового вопроса введите /reset."
                                    : "Не удалось уточнить условие. История очищена. Задайте вопрос целиком."
                    );
                    continue;
                }
                boolean standalone = activeRequest.equalsIgnoreCase(update);
                String query = "en".equalsIgnoreCase(language)
                        ? activeRequest
                        : generator.searchQuery(standalone ? question : activeRequest, language);

                if (parent.isVerbose()) {
                    error.println("Язык поиска: " + language);
                    error.println("Вопрос с учётом условий: " + activeRequest);
                    error.println("Поисковый запрос: " + query);
                }
                var result = search.search(query, TOP_FRAGMENTS);
                var fragments = result.hits().stream()
                        .map(hit -> documents.get(hit.id())).toList();

                if (compareTemplate) {
                    error.println("Фрагменты по порядку: " + fragments.stream().map(Document::id).toList());
                    error.println("Шаблон: " + TemplateGenerator.generate(query, result));
                }

                if (fragments.isEmpty()) {
                    reply.print("Документ не найден.");
                    continue;
                }

                try {
                    String resolved = standalone ? question : query;
                    String followUp = standalone ? "" : question;
                    var answer = generator.answer(resolved, followUp, fragments, part -> reply.print(part.text()));
                    reply.sources(answer.sourceIds());
                    history.remember(answer);
                } catch (IOException e) {
                    throw new InvalidInputException("Поток ответа прерван: " + e.getMessage());
                }
            } catch (InvalidInputException e) {
                terminal.failure(e.getMessage());
            }
        }
    }
}
