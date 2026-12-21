package ru.nlp.semantic.generation.qwen;

import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.regex.MatchResult;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.preprocessing.TextPreprocessor;

import lombok.AccessLevel;
import lombok.NoArgsConstructor;

/** Сохраняет идентификаторы при переводе и проверяет названия в текстах выбранных источников. */
@NoArgsConstructor(access = AccessLevel.PRIVATE)
final class QueryIdentifiers {

    private static final Pattern WORD = Pattern.compile("@?[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)*");

    private static final Pattern IDENTIFIER_MARK = Pattern.compile("@|[a-z][A-Z]|_|[0-9]");

    private static final Pattern CYRILLIC = Pattern.compile("\\p{IsCyrillic}");

    private static final Pattern LATIN_NAME = Pattern.compile("[A-Z][a-z]+");

    private static final Pattern QUOTED_NAME = Pattern.compile("«([А-ЯЁ][а-яё]+)»");

    private static final Pattern RUSSIAN_WORD = Pattern.compile("[а-я]+");

    static String restore(String query, String original) {
        var missing = new StringBuilder();

        for (String name : identifiers(original)) {
            var mention = mention(name).matcher(query);

            if (mention.find()) {
                query = mention.replaceAll(Matcher.quoteReplacement(name));
            } else {
                missing.append(name).append(' ');
            }
        }

        return missing + query;
    }

    /** После отказа не теряем предмет уточнения, если модель опустила его и не выбрала новый. */
    static String retainSubject(String previous, String update, String revised) {
        if (revised.isBlank() || revised.equalsIgnoreCase(update) || !identifiers(revised).isEmpty()) {
            return revised;
        }

        return restore(revised, previous);
    }

    /** Проверяем имена из действующего вопроса, без отменённых условий из текста уточнения. */
    static List<String> required(String question, String userTurn, List<Document> fragments) {
        var names = identifiers(question);

        // Одно название латиницей может обозначать предмет вопроса. Несколько слов с прописной
        // буквы часто описывают окружение, и требовать их все в каждой ссылке нельзя.

        if (CYRILLIC.matcher(userTurn).find()) {
            var titles = WORD.matcher(userTurn).results().map(MatchResult::group)
                    .filter(LATIN_NAME.asMatchPredicate())
                    .filter(name -> mention(name).matcher(question).find()).distinct().toList();

            if (titles.size() == 1) {
                names.add(titles.getFirst());
            }
        }

        // Сопоставляем названия в кавычках с падежными формами в запросе.

        if (CYRILLIC.matcher(question).find()) {
            var stems = RUSSIAN_WORD.matcher(normalize(question)).results().map(MatchResult::group)
                    .map(TextPreprocessor::stem).toList();

            for (var fragment : fragments) {
                var quoted = QUOTED_NAME.matcher(fragment.text());

                while (quoted.find()) {
                    String name = quoted.group(1);

                    if (stems.contains(TextPreprocessor.stem(normalize(name)))) {
                        names.add(name);
                    }
                }
            }
        }

        return List.copyOf(names);
    }

    private static String normalize(String text) {
        return text.toLowerCase(Locale.ROOT).replace('ё', 'е');
    }

    static Optional<String> missing(List<String> names, List<Document> documents) {
        for (String name : names) {
            var pattern = mention(name);

            if (documents.stream().noneMatch(document -> pattern.matcher(document.text()).find())) {
                return Optional.of(name);
            }
        }

        return Optional.empty();
    }

    private static Pattern mention(String name) {
        String bare = name.startsWith("@") ? name.substring(1) : name;

        return Pattern.compile(
                "(?<![\\p{L}0-9_@])@?" + Pattern.quote(bare) + "(?![\\p{L}0-9_])",
                Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE
        );
    }

    private static LinkedHashSet<String> identifiers(String text) {
        var names = new LinkedHashSet<String>();
        var words = WORD.matcher(text);

        while (words.find()) {
            String word = words.group();

            if (IDENTIFIER_MARK.matcher(word).find()) {
                names.add(word);
            }
        }

        return names;
    }
}
