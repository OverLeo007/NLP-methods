package ru.nlp.semantic.generation.qwen;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;

import lombok.AccessLevel;
import lombok.NoArgsConstructor;

/** Согласует новую формулировку с прежней задачей, сохраняя текст вне локальной замены. */
@NoArgsConstructor(access = AccessLevel.PRIVATE)
final class DialogueContext {

    private static final Pattern WORD = Pattern.compile("[\\p{L}\\p{N}_@]+(?:[-.][\\p{L}\\p{N}_@]+)*");

    private record Word(
            String key,
            int start,
            int end
    ) {}

    private record Anchor(
            int oldIndex,
            int newIndex
    ) {}

    static boolean keepsAllWords(String previous, String draft) {
        var oldWords = words(previous);
        var newWords = words(draft);
        int consumed = 0;

        for (var word : newWords) {
            if (consumed < oldWords.size() && word.key().equals(oldWords.get(consumed).key())) {
                consumed++;
            }
        }

        return newWords.size() > oldWords.size() && consumed == oldWords.size();
    }

    /** Удаляет значение только при однозначном буквальном совпадении в обеих формулировках. */
    static String removeSuperseded(String previous, String draft, String obsolete) {
        obsolete = obsolete.replaceAll("^[\\p{P}\\s]+|[\\p{P}\\s]+$", "");

        if (obsolete.isBlank() || previous.equalsIgnoreCase(obsolete)) {
            return draft;
        }
        var phrase = Pattern.compile(
                "(?<![\\p{L}\\p{N}_])" + Pattern.quote(obsolete)
                        + "(?![\\p{L}\\p{N}_])",
                Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE
        );
        var oldMatch = phrase.matcher(previous);
        var match = phrase.matcher(draft);

        if (!oldMatch.find() || oldMatch.find() || !match.find()) {
            return draft;
        }
        int start = match.start();
        int end = match.end();

        return match.find()
                ? draft
                : (draft.substring(0, start) + draft.substring(end)).replaceAll(" {2,}", " ").strip();
    }

    static String revise(String original, String update, String draft) {
        var oldWords = words(original);
        var newWords = words(draft);
        var updateWords = words(update).stream().map(Word::key).toList();

        if (newWords.stream().map(Word::key).toList().equals(updateWords)) {
            return draft;
        }
        Set<String> novel = new HashSet<>(updateWords);
        oldWords.forEach(word -> novel.remove(word.key()));
        var anchors = anchors(oldWords, newWords);
        String replacement = null;
        int oldStart = 0;
        int newStart = 0;

        for (var anchor : anchors) {
            var removed = oldWords.subList(oldStart, anchor.oldIndex());
            var added = newWords.subList(newStart, anchor.newIndex());

            if (added.stream().anyMatch(word -> novel.contains(word.key()))) {
                // Несколько замен или чистое добавление требуют новой формулировки целиком.

                if (replacement != null || removed.isEmpty()) {
                    return draft;
                }
                String value = draft.substring(added.getFirst().start(), added.getLast().end());
                replacement = original.substring(0, removed.getFirst().start()) + value
                        + original.substring(removed.getLast().end());
            } else if (
                removed.stream().anyMatch(
                        word -> updateWords.contains(word.key())
                                && newWords.stream().noneMatch(candidate -> candidate.key().equals(word.key()))
                )
            ) {
                // Уточнение также отменяет условие за пределами замены.

                return draft;
            }
            oldStart = anchor.oldIndex() + 1;
            newStart = anchor.newIndex() + 1;
        }

        return replacement == null ? draft : replacement;
    }

    private static List<Word> words(String text) {
        var result = new ArrayList<Word>();
        var matcher = WORD.matcher(text);

        while (matcher.find()) {
            result.add(new Word(matcher.group().toLowerCase(Locale.ROOT), matcher.start(), matcher.end()));
        }

        return result;
    }

    /** Совпадающие слова в исходном порядке (наибольшая общая подпоследовательность). */
    private static List<Anchor> anchors(List<Word> before, List<Word> after) {
        int n = before.size();
        int m = after.size();
        int[][] length = new int[n + 1][m + 1];

        for (int i = n - 1; i >= 0; i--) {
            for (int j = m - 1; j >= 0; j--) {
                length[i][j] = before.get(i).key().equals(after.get(j).key())
                        ? 1 + length[i + 1][j + 1]
                        : Math.max(length[i + 1][j], length[i][j + 1]);
            }
        }

        var result = new ArrayList<Anchor>();
        int i = 0;
        int j = 0;

        while (i < n && j < m) {
            if (before.get(i).key().equals(after.get(j).key())) {
                result.add(new Anchor(i++, j++));
            } else if (length[i + 1][j] >= length[i][j + 1]) {
                i++;
            } else {
                j++;
            }
        }

        result.add(new Anchor(n, m));

        return result;
    }
}
