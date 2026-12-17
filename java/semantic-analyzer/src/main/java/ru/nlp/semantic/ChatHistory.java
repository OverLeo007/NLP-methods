package ru.nlp.semantic;

import java.io.IOException;
import java.util.Locale;
import java.util.regex.Pattern;

import ru.nlp.semantic.generation.qwen.CitedAnswer;

/** Условия текущего вопроса, подтверждённый ответ и не более одного ожидающего уточнения. */
final class ChatHistory {

    private static final Pattern RESET = Pattern.compile(
            "(?iu)(?:/reset|(?:.*[,!]\\s*)?(?:отбой|отмена|хватит|стоп)"
                    + "|(?:(?:хочу|давай|начни|начать)\\s+)?новый\\s+(?:диалог|чат)(?:\\s+хочу)?)[.!]*"
    );

    private static final Pattern DISMISS = Pattern.compile(
            "(?iu)(?:(?:ок(?:ей)?|ладно|хорошо)[,!.\\s]+)?"
                    + "(?:не\\s*важно|забей(?:\\s+на\\s+(?:него|неё|нее|это))?"
                    + "|забудь(?:\\s+об?\\s+(?:нём|нем|ней|этом))?)"
                    + "(?:\\s*[,!.:—-]+\\s*|$)(.*)"
    );

    @FunctionalInterface
    interface Revision {

        String revise(String request, String changes, String answer) throws IOException, InterruptedException;
    }

    private String request = "";

    private String previousAnswer = "";

    private String confirmedRequest = "";

    private String missingName = "";

    private String pendingUpdate = "";

    /** Разбирает управление диалогом до перевода. Пустая строка означает полный сброс. */
    String prepareQuestion(String input) {
        if (RESET.matcher(input).matches()) {
            reset();

            return "";
        }
        var dismiss = DISMISS.matcher(input);

        if (!dismiss.matches()) {
            return input;
        }
        String question = dismiss.group(1).strip();

        if (question.isEmpty()) {
            reset();
        } else if (!missingName.isEmpty() || awaitingClarification()) {
            discardRejectedRequest();
        } else {
            return input;
        }

        return question;
    }

    boolean awaitingClarification() {
        return !pendingUpdate.isEmpty();
    }

    String revise(String update, Revision revision) throws IOException, InterruptedException {
        String changes = awaitingClarification() ? pendingUpdate + "\nClarification: " + update : update;
        String revised = request.isEmpty() ? update : revision.revise(request, changes, previousAnswer);

        if (revised.isEmpty()) {
            if (awaitingClarification()) {
                reset();
            } else {
                pendingUpdate = update;
            }

            return "";
        }

        if (revised.equalsIgnoreCase(update)) {
            confirmedRequest = "";
        }
        request = revised;
        previousAnswer = "";
        pendingUpdate = "";

        return request;
    }

    void remember(CitedAnswer answer) {
        if (!missingName.isEmpty() && missingName.equalsIgnoreCase(answer.missingName())) {
            // Одно уточнение может ссылаться на ненайденный объект. Дальше не навязываем его.
            discardRejectedRequest();

            return;
        }
        missingName = answer.missingName();

        if (!answer.sourceIds().isEmpty()) {
            confirmedRequest = request;
            previousAnswer = answer.text();
        }
    }

    private void reset() {
        confirmedRequest = "";
        discardRejectedRequest();
    }

    private void discardRejectedRequest() {
        if (
            !missingName.isEmpty()
                    && confirmedRequest.toLowerCase(Locale.ROOT).contains(missingName.toLowerCase(Locale.ROOT))
        ) {
            confirmedRequest = "";
        }
        request = confirmedRequest;
        missingName = "";
        previousAnswer = "";
        pendingUpdate = "";
    }
}
