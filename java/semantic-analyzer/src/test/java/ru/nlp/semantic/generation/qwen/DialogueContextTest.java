package ru.nlp.semantic.generation.qwen;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;

class DialogueContextTest {

    @Test
    void restoresBackgroundOmittedByParaphraseAndReplacesOnlyTheRequestedValue() {
        String source = "For our library, how can we reserve four seats by email for Tuesday?";
        String draft = "How can we reserve six seats for Tuesday?";
        assertThat(DialogueContext.revise(source, "Make that six seats.", draft))
                .isEqualTo("For our library, how can we reserve six seats by email for Tuesday?");
    }

    @Test
    void handlesAnotherChangeAndResetsForAnIndependentQuestion() {
        String source = "What is the price of a bicycle in Lyon?";
        String paris = DialogueContext.revise(source, "And in Paris?", "What is the price of a bicycle in Paris?");
        assertThat(paris).doesNotContain("Lyon").contains("bicycle", "Paris");
        String next = "How do I bake bread?";
        assertThat(DialogueContext.revise(paris, next, next)).isEqualTo(next);
    }

    @Test
    void removesOnlyAnUnambiguousObsoleteValueWhenTheDraftMerelyAppendsAnAlternative() {
        String previous = "Can I sign in pencil on Monday?";
        String draft = "Can I sign in pencil on Monday with ink?";
        assertThat(DialogueContext.keepsAllWords(previous, draft)).isTrue();
        assertThat(DialogueContext.removeSuperseded(previous, draft, "in pencil"))
                .isEqualTo("Can I sign on Monday with ink?");
        assertThat(DialogueContext.removeSuperseded(previous, draft, "ink")).isEqualTo(draft);
        assertThat(DialogueContext.removeSuperseded(previous, draft, "\"in pencil\""))
                .isEqualTo("Can I sign on Monday with ink?");
        assertThat(DialogueContext.removeSuperseded(previous, draft, "")).isEqualTo(draft);
        assertThat(DialogueContext.removeSuperseded(previous, draft + " In pencil?", "in pencil"))
                .isEqualTo(draft + " In pencil?");
    }

    @Test
    void keepsTheWholeRevisionForMultipleChangesOrAnExplicitCancellation() {
        String source = "Can I book a red table in Lyon with breakfast?";
        String draft = "Can I book a blue table in Paris?";
        assertThat(DialogueContext.revise(source, "Blue, in Paris, without breakfast.", draft)).isEqualTo(draft);
        assertThat(DialogueContext.revise(source, "Blue, without breakfast.", "Can I book a blue table in Lyon?"))
                .isEqualTo("Can I book a blue table in Lyon?");
    }
}
