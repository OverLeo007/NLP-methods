package ru.nlp.semantic;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.PrintWriter;
import java.io.StringReader;
import java.io.StringWriter;
import java.util.List;

import org.junit.jupiter.api.Test;

class ChatTerminalTest {

    private final StringWriter output = new StringWriter();

    private final StringWriter error = new StringWriter();

    private ChatTerminal terminal(boolean interactive, boolean color) {
        return new ChatTerminal(new PrintWriter(output, true), new PrintWriter(error, true), interactive, color);
    }

    @Test
    void promptsBeforeInputAndStreamsOneLabelThenAllSources() throws IOException {
        var terminal = terminal(true, false);
        var input = new BufferedReader(new StringReader("Вопрос\n"));
        assertThat(terminal.readLine(input)).isEqualTo("Вопрос");
        assertThat(output.toString()).isEqualTo(System.lineSeparator() + "Вы › ");
        output.getBuffer().setLength(0);

        try (var reply = terminal.beginReply(false)) {
            assertThat(error.toString()).isEqualTo("Бот › Думаю...");
            reply.print("Первый");
            assertThat(output.toString()).isEqualTo("Бот › Первый");
            assertThat(error.toString()).endsWith("\r" + " ".repeat("Бот › Думаю...".length()) + "\r");
            reply.print(" фрагмент.");
            reply.sources(List.of("a", "https://example.org/ref#L10"));
        }

        assertThat(output.toString()).isEqualToNormalizingNewlines("""
                Бот › Первый фрагмент.
                      ↳ a
                      ↳ https://example.org/ref#L10
                """);
    }

    @Test
    void pipedTranscriptHasBothRolesAndNoEscapeCodesOrEchoAtEndOfInput() throws IOException {
        var terminal = terminal(false, true);
        var input = new BufferedReader(new StringReader("Вопрос\n/reset\n"));
        terminal.readLine(input);

        try (var reply = terminal.beginReply(false)) {
            reply.print("Нет сведений.");
        }

        terminal.readLine(input);
        terminal.notice("История очищена.");
        assertThat(terminal.readLine(input)).isNull();
        assertThat(output.toString()).isEqualToNormalizingNewlines("""

                Вы › Вопрос
                Бот › Нет сведений.

                Вы › /reset
                Чат › История очищена.
                """);
        assertThat(error.toString()).isEqualTo("Думаю..." + System.lineSeparator());
    }

    @Test
    void verboseOutputDoesNotEraseLogsAndSeparatesErrorsFromPartialAnswers() {
        var terminal = terminal(true, true);

        try (var reply = terminal.beginReply(true)) {
            reply.print("Часть ответа");
        }

        terminal.failure("Связь прервана.");
        assertThat(output.toString()).contains("\u001b[", "Бот ›").endsWith("Часть ответа" + System.lineSeparator());
        assertThat(error.toString()).startsWith("Думаю..." + System.lineSeparator())
                .contains("Ошибка ›", "Связь прервана.");
    }
}
