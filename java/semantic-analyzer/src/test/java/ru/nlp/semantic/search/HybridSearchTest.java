package ru.nlp.semantic.search;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import java.io.IOException;
import java.util.List;

import org.junit.jupiter.api.Test;

import ru.nlp.semantic.TestComponents;
import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.model.base.dto.EncodedText;
import ru.nlp.semantic.model.base.vectorization.TextVectorizer;
import ru.nlp.semantic.search.dto.SearchHit;

class HybridSearchTest {

    @Test
    void scoresDistinctTermsUsingDocumentFrequencyTermFrequencyAndLength() throws IOException {
        var documents = List.of(
                document("b", "flux"),
                document("a", "flux"),
                document("c", "flux flux flux"),
                document("d", "flux buffer buffer"),
                document("e", "client")
        );
        var index = new Bm25Index(documents, TestComponents.preprocessor());
        var hits = index.search(List.of("flux", "flux"));
        assertThat(hits).isEqualTo(index.search(List.of("flux")));
        assertThat(hits).extracting(hit -> hit.document().id()).containsExactly("c", "a", "b", "d");
        double idf = Math.log1p(1.5 / 4.5);
        double averageLength = 9.0 / 5;
        double expected = idf * 3 * 2.2 / (3 + 1.2 * (0.25 + 0.75 * 3 / averageLength));
        assertThat(hits.getFirst().score()).isCloseTo(expected, within(1e-12));
        assertThat(index.search(List.of("flux", "client")).getFirst().document().id()).isEqualTo("e");
        assertThat(index.search(List.of("absent"))).isEmpty();
    }

    @Test
    void mergesBothCompleteRankingsBeforeLimitingAndBreaksTiesById() {
        var semantic = List.of(hit("z"), hit("b"), hit("a"));
        var lexical = List.of(match("a", 3), match("b", 2), match("x", 1));
        var hits = RankFusion.merge(semantic, lexical, 5);
        assertThat(hits).extracting(SearchHit::id).containsExactly("a", "b", "z", "x");
        assertThat(RankFusion.merge(semantic, lexical, 1)).containsExactly(hits.getFirst());
        var top = hits.getFirst().ranking();
        assertThat(top.rrf()).isCloseTo(1.0 / 63 + 1.0 / 61, within(1e-15));
        assertThat(top.semanticRank()).isEqualTo(3);
        assertThat(top.bm25Rank()).isOne();
        assertThat(hits.get(2).ranking().bm25Rank()).isNull();
        assertThat(hits.get(3).cosine()).isNull();
        assertThat(RankFusion.merge(List.of(hit("z"), hit("a")), List.of(match("a", 2), match("z", 1)), 2))
                .extracting(SearchHit::id).containsExactly("a", "z");
    }

    @Test
    void retrievesLexicalOnlyDocumentsForUnknownQueriesAndKeepsSemanticOnlyMatches() throws IOException {
        var documents = List.of(document("api", "BodyToFlux"), document("synonym", "client"));
        var vectorizer = new TextVectorizer() {

            @Override
            public int dimensions() {
                return 1;
            }

            @Override
            public EncodedText encode(List<String> tokens) {
                boolean known = tokens.contains("client") || tokens.contains("consumer");

                return new EncodedText(new double[]{known ? 1 : 0}, known ? 1 : 0);
            }
        };
        var semantic = SearchSession.create(documents, TestComponents.preprocessor(), vectorizer);
        var hybrid = semantic.withBm25();
        assertThat(semantic.search("bodytoflux", 5).status()).isEqualTo("oov");
        var lexical = hybrid.search("bodytoflux", 5);
        assertThat(lexical.status()).isEqualTo("ok");
        assertThat(lexical.knownTokens()).isZero();
        assertThat(lexical.hits()).extracting(SearchHit::id).containsExactly("api");
        assertThat(lexical.hits().getFirst().ranking().semanticRank()).isNull();
        assertThat(lexical.hits().getFirst().excerpt()).isEqualTo("BodyToFlux");
        assertThat(hybrid.search("consumer", 1).hits()).extracting(SearchHit::id).containsExactly("synonym");
        assertThat(hybrid.search("unknown", 5).status()).isEqualTo("oov");
        assertThat(hybrid.search("?!", 5).status()).isEqualTo("empty_after_normalization");
    }

    private static Document document(String id, String text) {
        return new Document(id, id, text);
    }

    private static SearchHit hit(String id) {
        return new SearchHit(id, id, 1, id);
    }

    private static Bm25Index.Match match(String id, double score) {
        return new Bm25Index.Match(document(id, id), score);
    }
}
