package ru.nlp.semantic.search;

import java.util.Comparator;
import java.util.HashMap;
import java.util.List;

import ru.nlp.semantic.search.dto.SearchHit;
import ru.nlp.semantic.search.dto.SearchHit.Ranking;

import lombok.AccessLevel;
import lombok.NoArgsConstructor;
import lombok.RequiredArgsConstructor;

/** Объединение двух полных выдач по ID фрагмента методом Reciprocal Rank Fusion. */
@NoArgsConstructor(access = AccessLevel.PRIVATE)
final class RankFusion {

    private static final int K = 60;

    static List<SearchHit> merge(List<SearchHit> semantic, List<Bm25Index.Match> lexical, int top) {
        var candidates = new HashMap<String, Candidate>();

        for (int i = 0; i < semantic.size(); i++) {
            var hit = semantic.get(i);
            var candidate = new Candidate(hit);
            candidate.semanticRank = i + 1;
            candidates.put(hit.id(), candidate);
        }

        for (int i = 0; i < lexical.size(); i++) {
            var match = lexical.get(i);
            var candidate = candidates.computeIfAbsent(
                    match.document().id(),
                    ignored -> new Candidate(SearchHit.from(match.document(), null))
            );
            candidate.bm25Rank = i + 1;
            candidate.bm25 = match.score();
        }

        return candidates.values().stream().map(Candidate::result)
                .sorted(
                        Comparator.comparingDouble((SearchHit hit) -> hit.ranking().rrf()).reversed()
                                .thenComparing(SearchHit::id)
                )
                .limit(top).toList();
    }

    private static double contribution(Integer rank) {
        return rank == null ? 0 : 1.0 / (K + rank);
    }

    @RequiredArgsConstructor
    private static final class Candidate {

        private final SearchHit hit;

        private Integer semanticRank;

        private Integer bm25Rank;

        private Double bm25;

        private SearchHit result() {
            double score = contribution(semanticRank) + contribution(bm25Rank);

            return new SearchHit(
                    hit.id(),
                    hit.title(),
                    hit.cosine(),
                    hit.excerpt(),
                    hit.excerptTruncated(),
                    new Ranking(score, semanticRank, bm25Rank, bm25)
            );
        }
    }
}
