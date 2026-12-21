package ru.nlp.semantic.generation.qwen;

import java.io.IOException;
import java.net.ConnectException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpTimeoutException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.exception.InvalidInputException;

import lombok.extern.slf4j.Slf4j;

/** Один локальный процесс llama-server с Qwen на время диалога. */
@Slf4j
public final class QwenServer implements AutoCloseable {

    private static final Duration START_TIMEOUT = Duration.ofMinutes(2);

    private static final Duration PROBE_TIMEOUT = Duration.ofSeconds(2);

    private static final Duration ANSWER_TIMEOUT = Duration.ofMinutes(2);

    private static final String ANSWER_SCHEMA = """
            {"type":"object","properties":{
              "sources":{"type":"array","maxItems":5,"items":{"type":"integer","minimum":1,"maximum":%d}},
              "answer":{"type":"string"}},
             "required":["sources","answer"],"additionalProperties":false}
            """;

    private static final String QUERY_SCHEMA = """
            {"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false}
            """;

    private static final String LANGUAGE_SCHEMA = """
            {"type":"object","properties":{"language":{"enum":["%s"]}},"required":["language"],"additionalProperties":false}
            """
            .formatted(String.join("\",\"", Locale.getISOLanguages()));

    private final Process process;

    private final URI address;

    private final String alias;

    private final ObjectMapper json;

    private final String systemPrompt;

    private final String followUpPrompt;

    private final String supersededPrompt;

    private final List<Map<String, String>> followUpExamples;

    private final String queryPrompt;

    private final String languagePrompt;

    private final HttpClient http = HttpClient.newBuilder().proxy(HttpClient.Builder.NO_PROXY)
            .version(HttpClient.Version.HTTP_1_1).connectTimeout(PROBE_TIMEOUT).build();

    private final Thread shutdownHook;

    private QwenServer(ProcessBuilder builder, int port, String alias, ObjectMapper json) throws IOException {
        this.address = URI.create("http://127.0.0.1:" + port);
        this.alias = alias;
        this.json = json;
        this.shutdownHook = new Thread(this::stopProcess, "stop-llama-server");

        try {
            this.systemPrompt = readPrompt("/qwen-system-prompt.txt");
            this.followUpPrompt = readPrompt("/qwen-follow-up-prompt.txt").stripTrailing();
            this.supersededPrompt = readPrompt("/qwen-superseded-prompt.txt");
            this.followUpExamples = json.readValue(readPrompt("/qwen-follow-up-examples.json"), new TypeReference<>() {
            });
            this.queryPrompt = readPrompt("/qwen-query-prompt.txt");
            this.languagePrompt = readPrompt("/qwen-language-prompt.txt");
            this.process = builder.start();
        } catch (IOException | RuntimeException e) {
            http.shutdownNow();
            throw e;
        }
    }

    private static String readPrompt(String path) throws IOException {
        try (var stream = QwenServer.class.getResourceAsStream(path)) {
            if (stream == null) {
                throw new IOException("Ресурс с инструкцией Qwen отсутствует: " + path);
            }

            return new String(stream.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    /** Запускает локальный сервер с подготовленными весами на CPU. */
    public static QwenServer start(String executable, Path weights, ObjectMapper json, boolean verbose)
            throws IOException, InterruptedException {
        return start(executable, weights, json, verbose, "none");
    }

    /** Загружает веса на указанное устройство llama.cpp и дожидается готовности сервера. */
    public static QwenServer start(String executable, Path weights, ObjectMapper json, boolean verbose, String device)
            throws IOException, InterruptedException {
        if (device == null || device.isBlank()) {
            throw new InvalidInputException("Укажите устройство из llama-server --list-devices или none для CPU.");
        }
        int port;

        try (var socket = new ServerSocket(0, 1, InetAddress.getByName("127.0.0.1"))) {
            port = socket.getLocalPort();
        }

        String alias = "qwen-" + UUID.randomUUID();
        var builder = new ProcessBuilder(
                executable,
                "--model",
                weights.toString(),
                "--offline",
                "--device",
                device,
                "--gpu-layers",
                "none".equals(device) ? "0" : "all",
                "--ctx-size",
                "8192",
                "--parallel",
                "1",
                "--host",
                "127.0.0.1",
                "--port",
                Integer.toString(port),
                "--alias",
                alias,
                "--log-verbosity",
                verbose ? ("none".equals(device) ? "3" : "4") : "1"
        )
                .redirectOutput(ProcessBuilder.Redirect.DISCARD).redirectError(ProcessBuilder.Redirect.INHERIT);
        QwenServer server;

        try {
            server = new QwenServer(builder, port, alias, json);
        } catch (IOException e) {
            throw new IOException(
                    "Не удалось запустить " + executable + ". Укажите путь через --llama-server. "
                            + e.getMessage(),
                    e
            );
        }

        try {
            Runtime.getRuntime().addShutdownHook(server.shutdownHook);
            server.awaitReady();

            return server;
        } catch (IOException | InterruptedException | RuntimeException e) {
            server.close();
            throw e;
        }
    }

    private void awaitReady() throws IOException, InterruptedException {
        long start = System.nanoTime();

        while (System.nanoTime() - start < START_TIMEOUT.toNanos()) {
            if (!process.isAlive()) {
                throw new IOException("llama-server завершился при запуске, код " + process.exitValue());
            }

            try {
                var health = get("/health");

                if (health.statusCode() == 200) {
                    var models = get("/v1/models");

                    if (
                        models.statusCode() == 200
                                && alias.equals(json.readTree(models.body()).at("/data/0/id").asText())
                    ) {
                        return;
                    }
                    throw new IOException("По выбранному порту ответил другой сервер.");
                }

                if (health.statusCode() != 503) {
                    throw new IOException("Проверка готовности llama-server вернула HTTP " + health.statusCode());
                }
            } catch (ConnectException | HttpTimeoutException ignored) {
                // Пока модель загружается, сервер может ещё не принимать соединения.
            }

            Thread.sleep(200);
        }

        throw new IOException("llama-server не загрузил модель за " + START_TIMEOUT.toSeconds() + " с.");
    }

    private HttpResponse<String> get(String path) throws IOException, InterruptedException {
        var request = HttpRequest.newBuilder(address.resolve(path)).timeout(PROBE_TIMEOUT).GET().build();

        return http.send(request, HttpResponse.BodyHandlers.ofString());
    }

    /** Определяет язык поиска по небольшим отрывкам из разных частей корпуса. */
    public String detectLanguage(List<Document> documents) throws IOException, InterruptedException {
        var sample = new StringBuilder();
        int count = Math.min(3, documents.size());

        for (int i = 0; i < count; i++) {
            int index = (int) ((long) i * documents.size() / count);
            documents.get(index).text().codePoints().limit(400).forEachOrdered(sample::appendCodePoint);
            sample.append("\n\n");
        }

        String language = complete(languagePrompt, sample.toString(), "corpus_language", LANGUAGE_SCHEMA, 32)
                .path("language").asText("").strip();

        if (language.isEmpty()) {
            throw new InvalidInputException(
                    "Не удалось определить язык корпуса. Укажите --query-language при запуске."
            );
        }

        return language;
    }

    /** Обновляет задачу. Пустой результат означает, что прежнее условие нужно уточнить. */
    public String reviseQuestion(String previous, String update, String previousAnswer)
            throws IOException, InterruptedException {
        var messages = new ArrayList<Map<String, String>>();
        messages.add(Map.of("role", "system", "content", followUpPrompt));
        messages.addAll(followUpExamples);
        String input = "Old request: " + previous + "\nUser update: " + update;
        messages.add(Map.of("role", "user", "content", input));
        String draft = completionText(messages, null, null, 200).strip();

        if ("NEED_ANSWER".equalsIgnoreCase(draft)) {
            if (previousAnswer.isBlank()) {
                return previous + " " + update;
            }
            messages.set(
                    messages.size() - 1,
                    Map.of(
                            "role",
                            "user",
                            "content",
                            "Prior answer (for the reference only): " + previousAnswer + "\n" + input
                    )
            );
            draft = completionText(messages, null, null, 200).strip();

            if ("NEED_ANSWER".equalsIgnoreCase(draft)) {
                return previous + " " + update;
            }
        }

        if (DialogueContext.keepsAllWords(previous, draft) && !draft.equalsIgnoreCase(update)) {
            String obsolete = complete(
                    supersededPrompt,
                    "Old request: " + previous + "\nUser update: " + update,
                    "superseded_value",
                    QUERY_SCHEMA,
                    80
            ).path("query").asText("").strip();
            log.debug("Фраза, которую заменяет уточнение: {}", obsolete);
            String cleaned = DialogueContext.removeSuperseded(previous, draft, obsolete);

            if (!obsolete.isBlank() && draft.equals(cleaned)) {
                return "";
            }
            draft = cleaned;
        }

        String revised = DialogueContext.revise(previous, update, QueryIdentifiers.restore(draft, update));

        return previousAnswer.isBlank() ? QueryIdentifiers.retainSubject(previous, update, revised) : revised;
    }

    /** Переводит самостоятельный вопрос в один общий запрос для обоих методов поиска. */
    public String searchQuery(String question, String language) throws IOException, InterruptedException {
        var input = json.createObjectNode().put("targetLanguage", languageName(language))
                .put("text", question);
        String query = complete(queryPrompt, input.toString(), "search_query", QUERY_SCHEMA, 160)
                .path("query").asText("").strip();

        if (query.isEmpty()) {
            throw new InvalidInputException("Модель вернула пустой поисковый запрос.");
        }

        return QueryIdentifiers.restore(query, question);
    }

    private static String languageName(String language) {
        String name = Locale.forLanguageTag(language).getDisplayLanguage(Locale.ENGLISH);

        return name.isBlank() ? language : name;
    }

    /** Передаёт полные фрагменты в порядке выдачи и связывает цитаты ответа с их ID. */
    public CitedAnswer answer(String question, List<Document> fragments)
            throws IOException, InterruptedException {
        return answer(question, fragments, _ -> {
        });
    }

    /** Передаёт очередные части ответа по мере генерации. Первая часть содержит ID проверенных источников. */
    public CitedAnswer answer(String question, List<Document> fragments, Consumer<CitedAnswer> output)
            throws IOException, InterruptedException {
        return answer(question, "", fragments, output);
    }

    /** Проверяет имена в вопросе с учётом условий. Исходная реплика служит пояснением для модели. */
    public CitedAnswer answer(
            String question,
            String followUp,
            List<Document> fragments,
            Consumer<CitedAnswer> output
    ) throws IOException, InterruptedException {
        var names = QueryIdentifiers.required(question, followUp.isEmpty() ? question : followUp, fragments);
        var missing = QueryIdentifiers.missing(names, fragments);

        if (missing.isPresent()) {
            String name = missing.get();
            var answer = new CitedAnswer("В найденных фрагментах нет упоминания " + name + ".", List.of(), name);
            output.accept(answer);

            return answer;
        }
        String resolved = followUp.isEmpty() ? question : question + "\nТекущая реплика: " + followUp;

        var answer = generate(resolved, fragments, names, output);

        if (answer.missingName().isEmpty()) {
            return answer;
        }

        // Пока ничего не выведено, даём одну попытку с первым подходящим фрагментом исходной выдачи.
        var matching = fragments.stream()
                .filter(doc -> QueryIdentifiers.missing(names, List.of(doc)).isEmpty()).findFirst();

        if (matching.isEmpty()) {
            output.accept(answer);

            return answer;
        }
        log.info("Повторная генерация по фрагменту {}", matching.get().id());

        return generate(resolved, List.of(matching.get()), names, output);
    }

    private CitedAnswer generate(
            String resolved,
            List<Document> fragments,
            List<String> names,
            Consumer<CitedAnswer> output
    ) throws IOException, InterruptedException {
        var passages = new AnswerPassages(fragments);
        var subscriber = new StreamingAnswer(json, passages, fragments, names, output);
        var request = completionRequest(
                messages(systemPrompt, passages.context() + "\nВопрос:\n" + resolved),
                "cited_answer",
                ANSWER_SCHEMA.formatted(Math.max(1, passages.size())),
                512,
                true
        );
        var response = http.send(
                request,
                info -> info.statusCode() == 200
                        ? HttpResponse.BodySubscribers
                                .fromLineSubscriber(subscriber, ignored -> "", StandardCharsets.UTF_8, null)
                        : HttpResponse.BodySubscribers.ofString(StandardCharsets.UTF_8)
        );
        checkResponse(response);

        return subscriber.finish();
    }

    private static List<Map<String, String>> messages(String instruction, String input) {
        return List.of(Map.of("role", "system", "content", instruction), Map.of("role", "user", "content", input));
    }

    private JsonNode complete(String instruction, String input, String name, String schema, int maxTokens)
            throws IOException, InterruptedException {
        return json.readTree(completionText(messages(instruction, input), name, schema, maxTokens));
    }

    private String completionText(List<Map<String, String>> messages, String name, String schema, int maxTokens)
            throws IOException, InterruptedException {
        var request = completionRequest(messages, name, schema, maxTokens, false);
        var response = http.send(request, HttpResponse.BodyHandlers.ofString());
        checkResponse(response);
        var choice = json.readTree(response.body()).at("/choices/0");

        if ("length".equals(choice.path("finish_reason").asText())) {
            throw new InvalidInputException("Модель не успела завершить ответ в пределах лимита токенов.");
        }
        var content = choice.at("/message/content");

        if (!content.isTextual() || content.textValue().isBlank()) {
            throw new IOException("llama-server вернул пустой ответ.");
        }

        return content.textValue();
    }

    private HttpRequest completionRequest(
            List<Map<String, String>> messages,
            String name,
            String schema,
            int maxTokens,
            boolean stream
    ) throws IOException {
        var completion = json.createObjectNode().put("model", alias).put("temperature", 0).put("max_tokens", maxTokens);
        completion.put("stream", stream);
        completion.set("messages", json.valueToTree(messages));

        if (schema != null) {
            completion.putObject("response_format").put("type", "json_schema")
                    .putObject("json_schema").put("name", name).set("schema", json.readTree(schema));
        }
        var body = json.writeValueAsString(completion);

        return HttpRequest.newBuilder(address.resolve("/v1/chat/completions")).timeout(ANSWER_TIMEOUT)
                .header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body)).build();
    }

    private void checkResponse(HttpResponse<String> response) throws IOException {
        if (response.statusCode() != 200) {
            if (
                response.statusCode() == 400
                        && "exceed_context_size_error".equals(json.readTree(response.body()).at("/error/type").asText())
            ) {
                throw new InvalidInputException("Запрос не помещается в контекст Qwen.");
            }
            throw new IOException(
                    "Ошибка генерации llama-server (HTTP " + response.statusCode() + "): " + response.body()
            );
        }
    }

    private void stopProcess() {
        process.destroy();

        try {
            if (!process.waitFor(3, TimeUnit.SECONDS)) {
                process.destroyForcibly().waitFor();
            }
        } catch (InterruptedException e) {
            process.destroyForcibly();
            Thread.currentThread().interrupt();
        }
    }

    /** Останавливает процесс, запущенный для этого диалога. */
    @Override
    public void close() {
        stopProcess();
        http.shutdownNow();

        try {
            Runtime.getRuntime().removeShutdownHook(shutdownHook);
        } catch (IllegalStateException ignored) {
            // JVM уже выполняет обработчики завершения.
        }
    }
}
