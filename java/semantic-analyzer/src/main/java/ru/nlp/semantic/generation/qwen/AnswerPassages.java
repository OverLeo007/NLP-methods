package ru.nlp.semantic.generation.qwen;

import java.util.ArrayList;
import java.util.List;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.corpus.dto.Document;

/** Нумерует строки выдачи и восстанавливает выбранные цитаты по номерам. */
final class AnswerPassages {

    private record Passage(
            int fragment,
            String text
    ) {}

    private final List<Passage> passages = new ArrayList<>();

    private final StringBuilder context = new StringBuilder();

    AnswerPassages(List<Document> fragments) {
        for (int i = 0; i < fragments.size(); i++) {
            context.append("Фрагмент ").append(i + 1).append('\n');

            for (String line : fragments.get(i).text().lines().toList()) {
                if (!line.isBlank()) {
                    passages.add(new Passage(i + 1, line));
                    context.append('[').append(passages.size()).append("] ");
                }
                context.append(line).append('\n');
            }

            context.append('\n');
        }
    }

    String context() {
        return context.toString();
    }

    int size() {
        return passages.size();
    }

    JsonNode resolve(JsonNode reply, ObjectMapper json) {
        var result = json.createObjectNode();
        result.set("answer", reply.path("answer"));
        var selection = reply.path("sources");

        if (!selection.isArray()) {
            return result;
        }
        var quotes = result.putArray("sources");

        for (var number : selection) {
            if (!number.isInt() || number.intValue() < 1 || number.intValue() > size()) {
                result.remove("sources");

                return result;
            }
            var passage = passages.get(number.intValue() - 1);
            quotes.addObject().put("fragment", passage.fragment()).put("quote", passage.text());
        }

        return result;
    }
}
