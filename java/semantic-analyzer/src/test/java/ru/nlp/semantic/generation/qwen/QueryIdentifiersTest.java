package ru.nlp.semantic.generation.qwen;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import org.junit.jupiter.api.Test;

import ru.nlp.semantic.corpus.dto.Document;

class QueryIdentifiersTest {

    @Test
    void restoresLostSubjectAndAnnotationSpellingWithoutDuplicatingMentions() {
        assertThat(QueryIdentifiers.restore("GET method annotation", "Как указать GET для @HttpExchange?"))
                .isEqualTo("@HttpExchange GET method annotation");
        assertThat(QueryIdentifiers.restore("httpexchange using restclient", "@HttpExchange и RestClient"))
                .isEqualTo("@HttpExchange using RestClient");
    }

    @Test
    void restoresProductCodesFromAnUnrelatedCatalog() {
        assertThat(QueryIdentifiers.restore("horaires du train ab-17", "Когда прибывает AB-17?"))
                .isEqualTo("horaires du train AB-17");
        assertThat(QueryIdentifiers.restore("où arrive le train cd-24", "А для CD-24?"))
                .isEqualTo("où arrive le train CD-24");
    }

    @Test
    void preservesKeywordQueriesAndMatchesWholeIdentifiers() {
        String query = "stream decoded objects TEXT_EVENT_STREAM bodyToFlux Quote";
        assertThat(QueryIdentifiers.restore(query, query)).isEqualTo(query);
        assertThat(QueryIdentifiers.restore("myrestclienthelper", "Как использовать RestClient?"))
                .isEqualTo("RestClient myrestclienthelper");
    }

    @Test
    void rejectsSimilarNamesAndIgnoresMetadataNotShownToTheModel() {
        var fragments = List.of(new Document("RestController", "RestController", "RestClient, MyRestController2"));
        String question = "Можно создать RestController?";
        var names = QueryIdentifiers.required(question, question, fragments);
        assertThat(QueryIdentifiers.missing(names, fragments)).contains("RestController");
        assertThat(QueryIdentifiers.missing(List.of("RestClient"), fragments)).isEmpty();
    }

    @Test
    void doesNotRequireEveryEnvironmentWordInTheApiExample() {
        String question = "Как в Spring Boot получить JSON через Java-интерфейс с @HttpExchange?";
        var fragments = List.of(new Document("example", "", "Declare an interface with @HttpExchange methods."));
        var names = QueryIdentifiers.required(question, question, fragments);
        assertThat(names).containsExactly("@HttpExchange");
        assertThat(QueryIdentifiers.missing(names, fragments)).isEmpty();
    }

    @Test
    void retainsTheMissingSubjectOnlyForAContinuationWithoutANewName() {
        String previous = "Can a RestController be created?";
        String draft = "Can a factory of controllers be created?";
        assertThat(QueryIdentifiers.retainSubject(previous, "What about a factory?", draft))
                .isEqualTo("RestController " + draft);
        assertThat(QueryIdentifiers.retainSubject(previous, "And RestClient?", "Can I create RestClient?"))
                .isEqualTo("Can I create RestClient?");
        assertThat(QueryIdentifiers.retainSubject(previous, "How to make tea?", "How to make tea?"))
                .isEqualTo("How to make tea?");
    }

    @Test
    void acceptsNamesAcrossSeveralSourcesAndKeepsOnlyActiveTerms() {
        var fragments = List.of(
                new Document("client", "", "Use HttpExchange on the interface."),
                new Document("method", "", "Use @GetExchange here. Train AB-17.")
        );
        var names = QueryIdentifiers
                .required("Use @HttpExchange, GetExchange and AB-17", "А вместо RestClient?", fragments);
        assertThat(names).containsExactly("@HttpExchange", "GetExchange", "AB-17");
        assertThat(QueryIdentifiers.missing(names, fragments)).isEmpty();
        assertThat(QueryIdentifiers.required("Use Rust", "Замени Java на Rust", fragments)).containsExactly("Rust");
        assertThat(QueryIdentifiers.required("How do I pay?", "Сколько стоит доставка?", fragments)).isEmpty();
    }

    @Test
    void distinguishesQuotedNamesEvenWhenTheQuestionUsesAnotherCase() {
        var fragments = List.of(
                new Document("a", "", "У сервиса «Орион» срок 3 дня."),
                new Document("b", "", "У сервиса «Лира» срок 5 дней.")
        );
        var names = QueryIdentifiers.required("Какой срок у Ориона?", "А в тестовой среде?", fragments);
        assertThat(names).containsExactly("Орион");
        assertThat(QueryIdentifiers.missing(names, fragments)).isEmpty();
        assertThat(QueryIdentifiers.missing(names, List.of(fragments.getLast()))).contains("Орион");
    }
}
