package ru.nlp.semantic.generation.qwen;

import java.io.IOException;
import java.util.List;
import java.util.concurrent.Flow;
import java.util.function.Consumer;
import java.util.regex.Pattern;

import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.ObjectReader;

import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.exception.InvalidInputException;

import lombok.extern.slf4j.Slf4j;

/** Читает SSE llama.cpp и передаёт в терминал текст с проверенными источниками. */
@Slf4j
final class StreamingAnswer implements Flow.Subscriber<String> {

    // Грамматика llama.cpp выводит sources перед answer. При другом порядке ждём полный объект.
    private static final Pattern HEADER = Pattern.compile(
            "\\A\\s*\\{\\s*\"sources\"\\s*:\\s*(\\[[\\d,\\s]*])\\s*,\\s*\"answer\"\\s*:\\s*\""
    );

    private final ObjectMapper json;

    private final ObjectReader reader;

    private final AnswerPassages passages;

    private final List<Document> fragments;

    private final List<String> requiredNames;

    private final Consumer<CitedAnswer> output;

    private final StringBuilder event = new StringBuilder();

    private final StringBuilder raw = new StringBuilder();

    private final StringBuilder decoded = new StringBuilder();

    private JsonNode selection;

    private List<String> sourceIds;

    private int offset;

    private int printed;

    private boolean stopped;

    private boolean done;

    private IOException failure;

    private boolean truncated;

    StreamingAnswer(
            ObjectMapper json,
            AnswerPassages passages,
            List<Document> fragments,
            List<String> requiredNames,
            Consumer<CitedAnswer> output
    ) {
        this.json = json;
        this.reader = json.reader().with(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                .with(DeserializationFeature.FAIL_ON_READING_DUP_TREE_KEY);
        this.passages = passages;
        this.fragments = fragments;
        this.requiredNames = requiredNames;
        this.output = output;
    }

    @Override
    public void onSubscribe(Flow.Subscription subscription) {
        subscription.request(Long.MAX_VALUE);
    }

    @Override
    public void onNext(String line) {
        if (failure != null || done || truncated) {
            return;
        }

        if (line.startsWith("data:")) {
            event.append(line.substring(5)).append('\n');
        } else if (line.isEmpty() && !event.isEmpty()) {
            try {
                acceptEvent(event.toString().strip());
            } catch (IOException e) {
                failure = e;
            }

            event.setLength(0);
        }
    }

    private void acceptEvent(String data) throws IOException {
        if ("[DONE]".equals(data)) {
            done = true;

            return;
        }
        var chunk = reader.readTree(data);

        if (chunk == null || chunk.has("error")) {
            throw new IOException("Движок вернул ошибку в потоке ответа.");
        }
        var choice = chunk.at("/choices/0");
        var delta = choice.at("/delta/content");

        if (delta.isTextual() && !delta.textValue().isEmpty()) {
            if (stopped) {
                throw new IOException("Движок прислал текст после завершения генерации.");
            }
            raw.append(delta.textValue());
            preview();
        }
        String reason = choice.path("finish_reason").asText("");

        if ("length".equals(reason)) {
            truncated = true;
        } else if ("stop".equals(reason)) {
            stopped = true;
        }
    }

    private void preview() throws IOException {
        if (selection == null) {
            var header = HEADER.matcher(raw);

            if (!header.find()) {
                return;
            }
            selection = reader.readTree(header.group(1));
            offset = header.end();
        }

        // Декодируем только целые escape-последовательности внутри строки answer.
        int end = offset;

        while (end < raw.length() && raw.charAt(end) != '"') {
            if (raw.charAt(end) == '\\') {
                if (end + 1 == raw.length()) {
                    break;
                }
                int next = end + (raw.charAt(end + 1) == 'u' ? 6 : 2);

                if (next > raw.length()) {
                    break;
                }
                end = next;
            } else {
                end++;
            }
        }

        if (end == offset) {
            return;
        }

        decoded.append(json.readValue("\"" + raw.substring(offset, end) + "\"", String.class));
        offset = end;
        String text = decoded.toString().strip();

        if (text.isEmpty() || Character.isHighSurrogate(text.charAt(text.length() - 1))) {
            return;
        }

        if (sourceIds == null) {
            var partial = json.createObjectNode().put("answer", text);
            partial.set("sources", selection);
            sourceIds = resolve(partial).sourceIds();
        }

        if (!sourceIds.isEmpty()) {
            emit(text, sourceIds);
        }
    }

    private CitedAnswer resolve(JsonNode reply) {
        var cited = passages.resolve(reply, json);

        if (sourceIds == null) {
            log.info("Цитаты Qwen до сверки с фрагментами: {}", cited.path("sources"));
        }

        var answer = CitedAnswer.from(cited, fragments);

        // До первого токена и при завершении проверяем именно выбранные источники, а не всю выдачу.

        if (!requiredNames.isEmpty() && !answer.sourceIds().isEmpty()) {
            var sources = fragments.stream().filter(doc -> answer.sourceIds().contains(doc.id())).toList();
            var missing = QueryIdentifiers.missing(requiredNames, sources);

            if (missing.isPresent()) {
                String name = missing.get();

                return new CitedAnswer("Выбранные источники не упоминают " + name + ".", List.of(), name);
            }
        }

        return answer;
    }

    private void emit(String text, List<String> ids) {
        if (text.length() > printed) {
            output.accept(new CitedAnswer(text.substring(printed), printed == 0 ? ids : List.of()));
            printed = text.length();
        }
    }

    @Override
    public void onError(Throwable error) {
        failure = new IOException("Связь с движком прервалась.", error);
    }

    @Override
    public void onComplete() {
        // HttpClient завершает запрос после доставки всех строк подписчику.
    }

    CitedAnswer finish() throws IOException {
        if (failure != null) {
            throw failure;
        }

        if (truncated) {
            throw new InvalidInputException("Модель не успела завершить ответ в пределах лимита токенов.");
        }

        if (!done || !stopped) {
            throw new IOException("Не получено подтверждение завершения генерации.");
        }
        var reply = reader.readTree(raw.toString());

        if (reply == null || !reply.isObject()) {
            throw new IOException("Движок вернул пустой или некорректный ответ.");
        }
        var answer = resolve(reply);

        if (answer.missingName().isEmpty()) {
            emit(answer.text(), answer.sourceIds());
        }

        return answer;
    }
}
