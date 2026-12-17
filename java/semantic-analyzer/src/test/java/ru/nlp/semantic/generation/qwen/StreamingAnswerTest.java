package ru.nlp.semantic.generation.qwen;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.exception.InvalidInputException;

class StreamingAnswerTest {

    private final ObjectMapper json = new ObjectMapper();

    private final List<Document> documents = List.of(
            new Document("a", "A", "Первая строка."),
            new Document("b", "B", "Другая строка.")
    );

    private final List<CitedAnswer> parts = new ArrayList<>();

    private final StreamingAnswer stream = new StreamingAnswer(
            json,
            new AnswerPassages(documents),
            documents,
            List.of("строка"),
            parts::add
    );

    @Test
    void emitsBeforeStopAndPreservesEscapesUnicodeAndCitationOrderAcrossEveryBoundary() throws IOException {
        stream.onNext(": keep-alive");
        event("{\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}");
        String prefix = "{\"sources\":[2,1,2],\"answer\":\"  Уже";
        prefix.chars().forEach(c -> delta(Character.toString(c)));
        assertThat(parts.getFirst().sourceIds()).containsExactly("b", "a");
        assertThat(displayed()).isEqualTo("Уже");
        String suffix = " есть \\\"текст\\\"\\nC:\\\\abc и \\uD83D\\uDE03.  \"}";
        suffix.chars().forEach(c -> delta(Character.toString(c)));
        String expected = "Уже есть \"текст\"\nC:\\abc и 😃.";
        assertThat(displayed()).isEqualTo(expected);
        assertThat(parts.subList(1, parts.size())).allMatch(p -> p.sourceIds().isEmpty());
        stop();
        assertThat(stream.finish()).isEqualTo(new CitedAnswer(expected, List.of("b", "a")));
        assertThat(displayed()).isEqualTo(expected);
    }

    @Test
    void hidesGeneratedTextWhenThereIsNoEvidence() throws IOException {
        delta("{\"sources\":[],\"answer\":\"Произвольное утверждение.\"}");
        assertThat(parts).isEmpty();
        stop();
        assertThat(stream.finish().sourceIds()).isEmpty();
        assertThat(displayed()).isEqualTo("В найденных фрагментах этого не указано.");
    }

    @Test
    void rejectsAnUnknownSourceBeforePrintingAnyAnswerText() throws IOException {
        delta("{\"sources\":[1,9],\"answer\":\"Произвольное утверждение.\"}");
        assertThat(parts).isEmpty();
        stop();
        assertThat(stream.finish().text()).isEqualTo("Не удалось подтвердить ответ по найденным фрагментам.");
        assertThat(parts).hasSize(1);
    }

    @Test
    void withholdsTheFirstTokenAndHistoryWhenOnlyAnUncitedFragmentMentionsTheSubject() throws IOException {
        var candidates = List.of(
                new Document("client", "", "RestClient.create()"),
                new Document("controller", "", "Use @RestController.")
        );
        var guarded = new StreamingAnswer(
                json,
                new AnswerPassages(candidates),
                candidates,
                List.of("RestController"),
                parts::add
        );
        var chunk = json.createObjectNode();
        chunk.putArray("choices").addObject().put("finish_reason", "stop")
                .putObject("delta").put("content", "{\"sources\":[1],\"answer\":\"Вызовите RestClient.create().\"}");
        guarded.onNext("data: " + chunk);
        guarded.onNext("");
        assertThat(parts).isEmpty();
        guarded.onNext("data: [DONE]");
        guarded.onNext("");
        var rejected = guarded.finish();
        assertThat(rejected.missingName()).isEqualTo("RestController");
        assertThat(rejected.sourceIds()).isEmpty();
        assertThat(rejected.text()).contains("RestController").doesNotContain("RestClient.create()");
        assertThat(parts).isEmpty();
    }

    @Test
    void verifiesSourcesAtTheEndIfFieldsArriveInAnotherOrder() throws IOException {
        delta("{\"answer\":\"Другой порядок\",\"sources\":[2]}");
        assertThat(parts).isEmpty();
        stop();
        assertThat(stream.finish()).isEqualTo(new CitedAnswer("Другой порядок", List.of("b")));
        assertThat(parts).hasSize(1);
    }

    @Test
    void neverReturnsAPartialAnswerForHistoryAfterDisconnectionOrTruncation() {
        delta("{\"sources\":[1],\"answer\":\"Начало");
        assertThat(displayed()).isEqualTo("Начало");
        assertThatThrownBy(stream::finish).isInstanceOf(IOException.class);
        event("{\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}");
        event("[DONE]");
        assertThatThrownBy(stream::finish).isInstanceOf(InvalidInputException.class);
    }

    @Test
    void handlesAnErrorEventAndRequiresBothStopAndDone() {
        event("[DONE]");
        assertThatThrownBy(stream::finish).isInstanceOf(IOException.class);
        var broken = new StreamingAnswer(json, new AnswerPassages(documents), documents, List.of(), parts::add);
        broken.onNext("data: {\"error\":{\"message\":\"failure\"}}");
        broken.onNext("");
        assertThatThrownBy(broken::finish).isInstanceOf(IOException.class).hasMessageContaining("ошибку");
        assertThat(parts).isEmpty();
    }

    private String displayed() {
        return String.join("", parts.stream().map(CitedAnswer::text).toList());
    }

    private void delta(String text) {
        var chunk = json.createObjectNode();
        chunk.putArray("choices").addObject().putObject("delta").put("content", text);
        event(chunk.toString());
    }

    private void stop() {
        // Два поля data в одном событии SSE объединяются переводом строки.
        stream.onNext("data: {\"choices\":[{\"delta\":{},");
        stream.onNext("data: \"finish_reason\":\"stop\"}]}");
        stream.onNext("");
        event("[DONE]");
    }

    private void event(String data) {
        stream.onNext("data: " + data);
        stream.onNext("");
    }
}
