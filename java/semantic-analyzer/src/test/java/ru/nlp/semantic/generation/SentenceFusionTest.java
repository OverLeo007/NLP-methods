package ru.nlp.semantic.generation;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;

import org.junit.jupiter.api.Test;

import ru.nlp.semantic.TestComponents;

class SentenceFusionTest {

    private static final String DOCUMENT = "Планетарий показывает школьникам звёздное небо. "
            + "Планетарий показывает звёздное небо под куполом.";

    private final SentenceFusion generator = new SentenceFusion(TestComponents.preprocessor());

    SentenceFusionTest() throws IOException {
    }

    @Test
    void combinesEvidenceNeededFromBothSentences() {
        String answer = generator.answer("Что планетарий показывает школьникам под куполом?", DOCUMENT).orElseThrow();
        assertThat(answer).isEqualTo("Планетарий показывает школьникам звёздное небо под куполом.");
        assertThat(DOCUMENT).doesNotContain(answer);
    }

    @Test
    void keepsOriginalIfFusionAddsNoRequestedTerm() {
        assertThat(generator.answer("Что показывают школьникам?", DOCUMENT))
                .contains("Планетарий показывает школьникам звёздное небо.");
    }

    @Test
    void recognizesDurationWithoutRepeatingTheQuestion() {
        assertThat(generator.answer("А сколько времени?", DOCUMENT + " Экскурсия длится сорок минут."))
                .contains("Экскурсия длится сорок минут.");
        assertThat(generator.answer("А сколько времени?", DOCUMENT)).isEmpty();
    }

    @Test
    void avoidsTransferringNegationAndDeclinesUnrelatedQuestions() {
        String negative = DOCUMENT.replace("показывает школьникам", "не показывает школьникам");
        assertThat(generator.answer("Что планетарий показывает школьникам под куполом?", negative))
                .hasValueSatisfying(answer -> assertThat(negative).contains(answer));
        assertThat(generator.answer("Где купить велосипед?", DOCUMENT)).isEmpty();
    }
}
