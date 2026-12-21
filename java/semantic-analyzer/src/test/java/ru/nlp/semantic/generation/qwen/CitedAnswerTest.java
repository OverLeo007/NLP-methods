package ru.nlp.semantic.generation.qwen;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.util.List;

import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;

import ru.nlp.semantic.corpus.dto.Document;

class CitedAnswerTest {

    private final ObjectMapper json = new ObjectMapper();

    private final List<Document> fragments = List.of(
            new Document("first", "Клиент", "Создайте клиент."),
            new Document("stream#L62", "Поток", "Поток элементов:\n\t.bodyToFlux(Quote.class)"),
            new Document("headers#L20", "Заголовки", "Укажите MediaType.TEXT_EVENT_STREAM.")
    );

    @Test
    void mapsNumberedLinesToVerbatimEvidenceAndRejectsAnUnknownLine() throws IOException {
        var passages = new AnswerPassages(fragments);
        assertThat(passages.context()).contains("[3] \t.bodyToFlux(Quote.class)");
        var selected = passages.resolve(json.readTree("{\"sources\":[3,1],\"answer\":\"Ответ\"}"), json);
        assertThat(selected.at("/sources/0/quote").textValue()).isEqualTo("\t.bodyToFlux(Quote.class)");
        assertThat(CitedAnswer.from(selected, fragments).sourceIds()).containsExactly("stream#L62", "first");
        var invalid = passages.resolve(json.readTree("{\"sources\":[1,99],\"answer\":\"Ответ\"}"), json);
        assertThat(CitedAnswer.from(invalid, fragments).sourceIds()).isEmpty();
    }

    @Test
    void resolvesOnlyQuotedFragmentsInCitationOrderAndDeduplicatesIds() throws IOException {
        var reply = json.readTree("""
                {"sources":[
                  {"fragment":3,"quote":"MediaType.TEXT_EVENT_STREAM"},
                  {"fragment":2,"quote":"Поток элементов: .bodyToFlux(Quote.class)"},
                  {"fragment":2,"quote":"Quote.class"}],
                 "answer":"Укажите тип потока и вызовите bodyToFlux."}
                """);
        var answer = CitedAnswer.from(reply, fragments);
        assertThat(answer.sourceIds()).containsExactly("headers#L20", "stream#L62");
        assertThat(answer.text()).contains("bodyToFlux");
    }

    @Test
    void usesUniqueVerbatimSourceWhenModelMisnumbersTheSameQuote() throws IOException {
        var reply = json.readTree("""
                {"sources":[{"fragment":1,"quote":"bodyToFlux(Quote.class)"},
                            {"fragment":2,"quote":"bodyToFlux(Quote.class)"}],
                 "answer":"Вызовите bodyToFlux(Quote.class)."}
                """);
        assertThat(CitedAnswer.from(reply, fragments).sourceIds()).containsExactly("stream#L62");
    }

    @Test
    void withholdsAnswerWhenAnyQuoteOrSourceCannotBeVerified() throws IOException {
        for (String invalid : List.of(
                "{\"fragment\":2,\"quote\":\"bodyToMono\"}",
                "{\"fragment\":4,\"quote\":\"Quote.class\"}",
                "{\"fragment\":2,\"quote\":\"\"}"
        )) {
            var reply = json.readTree("""
                    {"sources":[{"fragment":1,"quote":"Создайте клиент."},%s],"answer":"Вывод модели."}
                    """.formatted(invalid));
            var answer = CitedAnswer.from(reply, fragments);
            assertThat(answer.sourceIds()).isEmpty();
            assertThat(answer.text()).doesNotContain("Вывод модели");
        }
    }

    @Test
    void acceptsSeparateSentencesInOneSourceOnlyInTheirOriginalOrder() throws IOException {
        var documents = List.of(
                new Document("trip", "Поездка", "Начало экскурсии. Описание маршрута. Цена билета."),
                new Document("time", "Время", "Время сбора.")
        );
        var reply = json.readTree("""
                {"sources":[{"fragment":1,"quote":"Начало экскурсии. Цена билета."}],"answer":"Ответ"}
                """);
        assertThat(CitedAnswer.from(reply, documents).sourceIds()).containsExactly("trip");
        var source = (ObjectNode) reply.path("sources").get(0);
        source.put("quote", "Цена билета. Начало экскурсии.");
        assertThat(CitedAnswer.from(reply, documents).sourceIds()).isEmpty();
        source.put("quote", "Начало экскурсии. Время сбора.");
        assertThat(CitedAnswer.from(reply, documents).sourceIds()).isEmpty();
    }

    @Test
    void reportsMissingEvidenceWithoutAssigningFirstSource() throws IOException {
        var reply = json.readTree("""
                {"sources":[],"answer":"Неподтверждённое утверждение."}
                """);
        var answer = CitedAnswer.from(reply, fragments);
        assertThat(answer.sourceIds()).isEmpty();
        assertThat(answer.text()).isEqualTo("В найденных фрагментах этого не указано.");
    }
}
