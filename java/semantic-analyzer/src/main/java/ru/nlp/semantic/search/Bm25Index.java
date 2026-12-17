package ru.nlp.semantic.search;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;

import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.preprocessing.TextPreprocessor;

/** Обратный индекс токенов исходного корпуса с оценкой Okapi BM25. */
final class Bm25Index {

    private static final double K1 = 1.2;

    private static final double B = 0.75;

    private final List<Document> documents;

    private final int[] lengths;

    private final double averageLength;

    private final Map<String, List<Posting>> postings = new HashMap<>();

    Bm25Index(List<Document> documents, TextPreprocessor preprocessor) {
        this.documents = List.copyOf(documents);
        lengths = new int[documents.size()];
        long totalLength = 0;

        for (int i = 0; i < documents.size(); i++) {
            var tokens = preprocessor.tokens(documents.get(i).text());
            lengths[i] = tokens.size();
            totalLength += tokens.size();
            var frequencies = new HashMap<String, Integer>();

            for (String token : tokens) {
                frequencies.merge(token, 1, Integer::sum);
            }

            for (var term : frequencies.entrySet()) {
                postings.computeIfAbsent(term.getKey(), ignored -> new ArrayList<>())
                        .add(new Posting(i, term.getValue()));
            }
        }

        averageLength = documents.isEmpty() ? 0 : (double) totalLength / documents.size();
    }

    List<Match> search(List<String> tokens) {
        var scores = new HashMap<Integer, Double>();

        for (String term : new LinkedHashSet<>(tokens)) {
            var matches = postings.get(term);

            if (matches == null) {
                continue;
            }
            double idf = Math.log1p((documents.size() - matches.size() + 0.5) / (matches.size() + 0.5));

            for (var match : matches) {
                int i = match.documentIndex();
                int tf = match.frequency();
                double norm = 1 - B + B * lengths[i] / averageLength;
                scores.merge(i, idf * tf * (K1 + 1) / (tf + K1 * norm), Double::sum);
            }
        }

        return scores.entrySet().stream()
                .map(entry -> new Match(documents.get(entry.getKey()), entry.getValue()))
                .sorted(
                        Comparator.comparingDouble(Match::score).reversed()
                                .thenComparing(match -> match.document().id())
                )
                .toList();
    }

    record Match(
            /** Документ с совпадением. */
            Document document,
            /** Суммарная оценка BM25. */
            double score
    ) {}

    private record Posting(
            /** Порядковый номер документа в корпусе. */
            int documentIndex,
            /** Число вхождений термина в документ. */
            int frequency
    ) {}
}
