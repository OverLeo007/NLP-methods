package ru.nlp.semantic.generation;

import java.text.BreakIterator;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Pattern;

import org.springframework.stereotype.Component;

import ru.nlp.semantic.preprocessing.TextPreprocessor;

import lombok.RequiredArgsConstructor;

/** Строит ответ из совместимых формулировок одного документа по словам вопроса. */
@Component
@RequiredArgsConstructor
public class SentenceFusion {

    private static final Locale RUSSIAN = Locale.forLanguageTag("ru");

    private static final int MAX_SOURCES = 8;

    private static final Pattern SIMPLE_SENTENCE = Pattern.compile("[\\p{L}\\p{N}-]+(?: [\\p{L}\\p{N}-]+)*\\.");

    private static final Pattern QUALIFIER = Pattern.compile(
            "(?iuU)\\b(не|ни|без|только|кроме|если|лишь|вместо)\\b"
    );

    private static final Pattern DURATION_QUESTION = Pattern.compile(
            "(?iuU)\\b(сколько\\s+времени|как\\s+долго|какова\\s+(длительность|продолжительность))\\b"
    );

    private static final Pattern DURATION_UNIT = Pattern.compile(
            "(?iuU)\\b(секунд\\p{L}*|минут\\p{L}*|час(а|ов|ы)?|полчаса|сут(ки|ок)|день|дня|дней|недел\\p{L}*)\\b"
    );

    private final TextPreprocessor preprocessor;

    /** Выбирает ответ с наибольшим числом различных терминов вопроса. */
    public Optional<String> answer(String question, String document) {
        var terms = Set.copyOf(preprocessor.tokens(question));
        boolean duration = DURATION_QUESTION.matcher(question).find();
        var sentences = new ArrayList<Candidate>();
        var boundaries = BreakIterator.getSentenceInstance(RUSSIAN);
        boundaries.setText(document);
        int start = boundaries.first();

        for (int end = boundaries.next(); end != BreakIterator.DONE; end = boundaries.next()) {
            String text = document.substring(start, end).strip();
            start = end;
            var sentence = candidate(text, terms, duration);

            if (sentence.matches() > 0) {
                sentences.add(sentence);
            }
        }

        if (sentences.isEmpty()) {
            return Optional.empty();
        }
        var sources = sentences.stream().sorted(Comparator.comparingInt(Candidate::matches).reversed())
                .limit(MAX_SOURCES).toList();
        var best = sources.getFirst();

        for (var left : sources) {
            for (var right : sources) {
                String fused = fuse(left, right);

                if (fused != null) {
                    var combined = candidate(fused, terms, duration);

                    if (combined.matches() > best.matches()) {
                        best = combined;
                    }
                }
            }
        }

        return Optional.of(best.text());
    }

    private Candidate candidate(String text, Set<String> terms, boolean duration) {
        int matches = (int) preprocessor.tokens(text).stream().filter(terms::contains).distinct().count();

        if (duration) {
            matches = DURATION_UNIT.matcher(text).find() ? matches + 1 : 0;
        }
        var words = matches > 0 && text.length() <= 512
                && SIMPLE_SENTENCE.matcher(text).matches() && !QUALIFIER.matcher(text).find()
                        ? Arrays.asList(text.substring(0, text.length() - 1).split(" "))
                        : List.<String>of();

        return new Candidate(text, matches, words);
    }

    /*
     * Первый источник добавляет слова внутрь общей фразы, второй — в её конец. Обе исходные последовательности должны
     * сохраниться в результате целиком.
     */
    private static String fuse(Candidate left, Candidate right) {
        var first = left.words();
        var second = right.words();
        int prefix = 0;

        while (prefix < Math.min(first.size(), second.size()) && first.get(prefix).equals(second.get(prefix))) {
            prefix++;
        }

        if (prefix == 0 || prefix == Math.min(first.size(), second.size())) {
            return null;
        }

        for (int join = prefix + 1; join + 1 < first.size(); join++) {
            int end = prefix + first.size() - join;

            if (end < second.size() && first.subList(join, first.size()).equals(second.subList(prefix, end))) {
                return String.join(" ", first) + " " + String.join(" ", second.subList(end, second.size())) + ".";
            }
        }

        return null;
    }

    private record Candidate(
            String text,
            int matches,
            List<String> words
    ) {}
}
