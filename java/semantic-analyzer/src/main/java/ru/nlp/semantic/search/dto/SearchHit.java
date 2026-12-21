package ru.nlp.semantic.search.dto;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonInclude;

import ru.nlp.semantic.corpus.dto.Document;

/** Фрагмент документа с оценками участвовавших методов поиска. */
public record SearchHit(
        /** Уникальный идентификатор документа. */
        String id,
        /** Заголовок документа. */
        String title,
        /** Косинусное сходство с запросом. */
        @JsonInclude(JsonInclude.Include.NON_NULL) Double cosine,
        /** Начало исходного текста документа. */
        String excerpt,
        /** За последним символом фрагмента в документе есть продолжение. */
        @JsonIgnore boolean excerptTruncated,
        /** Вклад каждого метода и итог объединения в гибридном режиме. */
        @JsonInclude(JsonInclude.Include.NON_NULL) Ranking ranking
) {

    private static final int EXCERPT_LIMIT = 180;

    /** Создаёт результат векторного поиска с известной границей цитаты. */
    public SearchHit(String id, String title, double cosine, String excerpt, boolean excerptTruncated) {
        this(id, title, cosine, excerpt, excerptTruncated, null);
    }

    /** Создаёт результат, который содержит полный текст. */
    public SearchHit(String id, String title, double cosine, String excerpt) {
        this(id, title, cosine, excerpt, false);
    }

    /** Готовит цитату одинаково для лексических и векторных совпадений. */
    public static SearchHit from(Document document, Double cosine) {
        String text = document.text().replaceAll("\\s+", " ");
        int end = Math.min(EXCERPT_LIMIT, text.length());

        if (end < text.length() && Character.isHighSurrogate(text.charAt(end - 1))) {
            end--;
        }

        return new SearchHit(
                document.id(),
                document.title(),
                cosine,
                text.substring(0, end),
                end < text.length(),
                null
        );
    }

    /** Позиции начинаются с единицы. Для отсутствующего совпадения поле опускается. */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record Ranking(
            /** Сумма вкладов Reciprocal Rank Fusion. */
            double rrf,
            /** Позиция в векторной выдаче. */
            Integer semanticRank,
            /** Позиция в лексической выдаче. */
            Integer bm25Rank,
            /** Оценка совпадения токенов. */
            Double bm25
    ) {}
}
