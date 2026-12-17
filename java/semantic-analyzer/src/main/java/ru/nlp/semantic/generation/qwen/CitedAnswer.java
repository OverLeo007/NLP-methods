package ru.nlp.semantic.generation.qwen;

import java.util.LinkedHashSet;
import java.util.List;

import com.fasterxml.jackson.databind.JsonNode;

import ru.nlp.semantic.corpus.dto.Document;

/** Ответ и ID фрагментов, в которых найдены цитаты модели. */
public record CitedAnswer(
        /** Текст для пользователя. */
        String text,
        /** Уникальные ID источников в порядке цитирования. */
        List<String> sourceIds,
        /** Название, из-за которого ответ отклонён, или пустая строка. */
        String missingName
) {

    /** Создаёт ответ без отказа по конкретному названию. */
    public CitedAnswer(String text, List<String> sourceIds) {
        this(text, sourceIds, "");
    }

    /** Сохраняет неизменяемый список источников. */
    public CitedAnswer {
        sourceIds = List.copyOf(sourceIds);
    }

    static CitedAnswer from(JsonNode reply, List<Document> fragments) {
        var sources = reply.path("sources");
        var answer = reply.path("answer");
        var unconfirmed = new CitedAnswer("Не удалось подтвердить ответ по найденным фрагментам.", List.of());

        if (!sources.isArray() || !answer.isTextual()) {
            return unconfirmed;
        }

        if (sources.isEmpty()) {
            return new CitedAnswer("В найденных фрагментах этого не указано.", List.of());
        }

        if (answer.asText().isBlank()) {
            return unconfirmed;
        }
        var ids = new LinkedHashSet<String>();

        for (var source : sources) {
            var number = source.path("fragment");

            if (!number.isInt() || number.intValue() < 1 || number.intValue() > fragments.size()) {
                return unconfirmed;
            }
            var evidence = source.path("quote");

            if (!evidence.isTextual() || evidence.textValue().isBlank()) {
                return unconfirmed;
            }
            String[] sentences = normalize(evidence.textValue()).split("(?<=[.!?]) (?=\\p{Lu})");
            var document = fragments.get(number.intValue() - 1);

            if (!containsInOrder(document, sentences)) {
                // Модель может перепутать номера при точном цитировании другого фрагмента.
                var matches = fragments.stream().filter(fragment -> containsInOrder(fragment, sentences))
                        .toList();

                if (matches.size() != 1) {
                    return unconfirmed;
                }
                document = matches.getFirst();
            }
            ids.add(document.id());
        }

        return new CitedAnswer(answer.asText().strip(), List.copyOf(ids));
    }

    private static boolean containsInOrder(Document document, String[] sentences) {
        String text = normalize(document.text());
        int end = 0;

        for (String sentence : sentences) {
            int start = text.indexOf(sentence, end);

            if (start < 0) {
                return false;
            }
            end = start + sentence.length();
        }

        return true;
    }

    private static String normalize(String text) {
        return text.strip().replaceAll("\\s+", " ");
    }
}
