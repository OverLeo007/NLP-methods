package ru.nlp.semantic;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.List;

import picocli.CommandLine.Help.Ansi;

/** Оформляет реплики независимо от поиска и истории, оставляя потоковый вывод текста. */
final class ChatTerminal {

    private static final String THINKING = "Думаю...";

    private static final String BOT_LABEL = "Бот ›";

    private final PrintWriter output;

    private final PrintWriter error;

    private final boolean interactive;

    private final String user;

    private final String bot;

    private final String notice;

    private final String failure;

    ChatTerminal(PrintWriter output, PrintWriter error, boolean interactive, boolean color) {
        this.output = output;
        this.error = error;
        this.interactive = interactive;
        var ansi = interactive && color ? Ansi.ON : Ansi.OFF;
        user = ansi.string("@|bold,cyan Вы ›|@ ");
        bot = ansi.string("@|bold,green " + BOT_LABEL + "|@ ");
        notice = ansi.string("@|bold Чат ›|@ ");
        failure = ansi.string("@|bold,yellow Ошибка ›|@ ");
    }

    static ChatTerminal system(PrintWriter output, PrintWriter error) {
        var console = System.console();
        boolean interactive = console != null && console.isTerminal();
        boolean color = System.getenv("NO_COLOR") == null && !"dumb".equals(System.getenv("TERM"))
                && (Ansi.AUTO.enabled() || System.getenv("TERMINAL_EMULATOR") != null
                        || System.getenv("WT_SESSION") != null);

        return new ChatTerminal(output, error, interactive, color);
    }

    String readLine(BufferedReader input) throws IOException {
        if (interactive) {
            output.println();
            output.print(user);
            output.flush();
        }
        String line = input.readLine();

        // При чтении из конвейера терминал сам не показывает введённый текст.

        if (!interactive && line != null && !line.isBlank()) {
            output.println();
            output.println(user + line);
        }

        return line;
    }

    void notice(String text) {
        output.println(notice + text);
    }

    void failure(String text) {
        error.println(failure + text);
    }

    Reply beginReply(boolean diagnostics) {
        return new Reply(interactive && !diagnostics);
    }

    /** Одна строка ожидания и одна метка на весь ответ, независимо от числа частей SSE. */
    final class Reply implements AutoCloseable {

        private boolean waiting;

        private boolean started;

        private Reply(boolean inline) {
            waiting = inline;

            if (inline) {
                error.print(bot + THINKING);
                error.flush();
            } else {
                error.println(THINKING);
            }
        }

        void print(String text) {
            if (!started) {
                clearWaiting();
                output.print(bot);
                started = true;
            }
            output.print(text);
            output.flush();
        }

        void sources(List<String> ids) {
            for (String id : ids) {
                output.println();
                output.print("      ↳ " + id);
            }
        }

        private void clearWaiting() {
            if (waiting) {
                error.print("\r" + " ".repeat(BOT_LABEL.length() + 1 + THINKING.length()) + "\r");
                error.flush();
                waiting = false;
            }
        }

        /** Завершает и прерванную реплику, чтобы сообщение об ошибке начиналось с новой строки. */
        @Override
        public void close() {
            clearWaiting();

            if (started) {
                output.println();
            }
        }
    }
}
