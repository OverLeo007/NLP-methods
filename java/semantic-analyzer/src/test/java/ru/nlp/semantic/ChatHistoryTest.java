package ru.nlp.semantic;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.util.List;

import org.junit.jupiter.api.Test;

import ru.nlp.semantic.generation.qwen.CitedAnswer;

class ChatHistoryTest {

    private final ChatHistory history = new ChatHistory();

    private final ChatHistory.Revision unexpected = (_, _, _) -> {
        throw new AssertionError("Первый вопрос не требует уточнения");
    };

    @Test
    void preservesTheLastAnswerForOneClarificationAndDropsItAfterAnUnsupportedReply()
            throws IOException, InterruptedException {
        history.revise("Delivery in Kazan?", unexpected);
        history.remember(new CitedAnswer("Курьером за 450 рублей.", List.of("courier")));
        assertThat(history.revise("Pickup?", (_, _, _) -> "")).isEmpty();
        assertThat(history.awaitingClarification()).isTrue();
        String question = history.revise("Instead of courier", (previous, changes, answer) -> {
            assertThat(previous).isEqualTo("Delivery in Kazan?");
            assertThat(changes).isEqualTo("Pickup?\nClarification: Instead of courier");
            assertThat(answer).isEqualTo("Курьером за 450 рублей.");

            return "Pickup in Kazan?";
        });
        assertThat(question).isEqualTo("Pickup in Kazan?");
        assertThat(history.awaitingClarification()).isFalse();
        history.remember(new CitedAnswer("Нет сведений.", List.of()));
        history.revise("Samara?", (previous, changes, answer) -> {
            assertThat(previous).isEqualTo(question);
            assertThat(changes).isEqualTo("Samara?");
            assertThat(answer).isEmpty();

            return "Pickup in Samara?";
        });
    }

    @Test
    void stopsAfterOneUnresolvedClarificationAndStartsFresh() throws IOException, InterruptedException {
        history.revise("A controller factory?", unexpected);
        assertThat(history.revise("Rewrite it?", (_, _, _) -> "")).isEmpty();
        assertThat(history.revise("Use Rust", (_, _, _) -> "")).isEmpty();
        assertThat(history.awaitingClarification()).isFalse();
        assertThat(history.revise("How to use WebClient?", unexpected)).isEqualTo("How to use WebClient?");
    }

    @Test
    void resetsWithoutModelCallsEvenWhileAwaitingClarification() throws IOException, InterruptedException {
        for (String command : List.of(
                "/reset",
                "Отбой!",
                "да никакое, отбой",
                "Отмена",
                "Забей на него",
                "хватит",
                "Новый диалог хочу",
                "Начни новый чат!",
                "Неважно."
        )) {
            history.revise("First question", unexpected);
            history.remember(new CitedAnswer("Первый ответ", List.of("a")));
            history.revise("Change", (_, _, _) -> "");
            assertThat(history.prepareQuestion(command)).isEmpty();
            assertThat(history.awaitingClarification()).isFalse();
        }

        assertThat(history.revise("New topic", unexpected)).isEqualTo("New topic");
    }

    @Test
    void doesNotInterpretWordsInsideAQuestionAsCommands() {
        for (String input : List.of(
                "Что означает слово отбой?",
                "Как начать новый диалог в приложении?",
                "Хватит ли памяти?",
                "Не важно ли настроить таймаут?"
        )) {
            assertThat(history.prepareQuestion(input)).isEqualTo(input);
        }
    }

    @Test
    void dropsARejectedConstraintBeforeRevisingTheOriginalTask() throws IOException, InterruptedException {
        String original = "Which client should I use for REST?";
        history.revise(original, unexpected);
        history.remember(new CitedAnswer("Клиент", List.of("client")));
        history.revise("Use CompletableFeature", (_, _, _) -> "How to call REST using CompletableFeature?");
        history.remember(new CitedAnswer("Нет упоминания.", List.of(), "CompletableFeature"));

        assertThat(history.prepareQuestion("Окей, не важно. Просто хочу опрашивать много сервисов"))
                .isEqualTo("Просто хочу опрашивать много сервисов");
        history.revise("Call many services", (previous, changes, answer) -> {
            assertThat(previous).isEqualTo(original);
            assertThat(changes).isEqualTo("Call many services");
            assertThat(answer).isEmpty();

            return "Which client should I use for many REST calls?";
        });
    }

    @Test
    void permitsOneFollowUpAboutAMissingSubjectButDoesNotCarryItIndefinitely()
            throws IOException, InterruptedException {
        history.revise("Previous subject", unexpected);
        history.remember(new CitedAnswer("Ответ", List.of("doc")));
        history.revise("Create RestController?", (_, update, _) -> update);
        history.remember(new CitedAnswer("Нет в выдаче", List.of(), "RestController"));
        history.revise("A factory?", (previous, _, _) -> {
            assertThat(previous).isEqualTo("Create RestController?");

            return "Create a factory for RestController?";
        });
        history.remember(new CitedAnswer("Нет в цитатах", List.of(), "RestController"));
        assertThat(history.revise("A new question", unexpected)).isEqualTo("A new question");
    }

    @Test
    void doesNotRestoreTheCancelledNameFromAnEarlierSuccessfulSearch() throws IOException, InterruptedException {
        history.revise("How do I use WebClient?", unexpected);
        history.remember(new CitedAnswer("Ответ", List.of("client")));
        history.revise("And in another language?", (_, _, _) -> "How to use WebClient in another language?");
        history.remember(new CitedAnswer("Нет сведений.", List.of(), "WebClient"));
        assertThat(history.prepareQuestion("Забей на него. Как вызвать сервис?")).isEqualTo("Как вызвать сервис?");
        assertThat(history.revise("How to call a service?", unexpected)).isEqualTo("How to call a service?");
    }
}
