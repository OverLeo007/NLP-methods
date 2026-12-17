package ru.nlp.semantic.corpus.docs;

import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.List;
import java.util.TreeMap;
import java.util.regex.Pattern;

import com.fasterxml.jackson.annotation.JsonProperty;

/** Делит разделы AsciiDoc по абзацам, сохраняя пояснения и примеры кода вместе. */
final class AsciiDocChunks {

    private static final Pattern LANGUAGE = Pattern.compile("^\\[(?:source|configprops),\\s*([\\w+-]+).*]$");

    private static final Pattern INLINE = Pattern.compile("(?:xref|javadoc|configprop):([^\\s\\[]+)\\[([^]]*)]");

    private final URI page;

    private final int target;

    private final List<Chunk> chunks = new ArrayList<>();

    private final TreeMap<Integer, String> headings = new TreeMap<>();

    private final List<Unit> units = new ArrayList<>();

    private int headingLine;

    AsciiDocChunks(URI page, int target) {
        this.page = page;
        this.target = target;
    }

    List<Chunk> parse(List<String> lines, Examples examples) throws IOException {
        String language = "";
        boolean skipTab = false;
        var paragraph = new StringBuilder();
        int firstLine = 1;

        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i);
            var heading = SpringAsciiDoc.HEADING.matcher(line);
            var source = LANGUAGE.matcher(line);

            if (SpringAsciiDoc.FENCE.matcher(line).matches()) {
                endParagraph(firstLine, paragraph);
                int end = i + 1;

                while (end < lines.size() && !lines.get(end).equals(line)) {
                    end++;
                }

                if (end == lines.size()) {
                    throw new IOException("Незакрытый блок " + line + " в строке " + (i + 1));
                }

                if (!skipTab && !language.equals("kotlin") && !line.startsWith("/")) {
                    code(i + 1, language, String.join("\n", lines.subList(i + 1, end)));
                }
                i = end;
                language = "";
                continue;
            }

            if (line.matches("={4,}") || line.equals("Java::") || line.equals("Kotlin::")) {
                endParagraph(firstLine, paragraph);
                skipTab = line.equals("Kotlin::");
                continue;
            }

            if (skipTab) {
                continue;
            }

            if (heading.matches()) {
                endParagraph(firstLine, paragraph);
                endSection();
                int level = heading.group(1).length();
                headings.tailMap(level).clear();
                headings.put(level, heading.group(2).replace("`", "").strip());
                headingLine = i + 1;
            } else if (source.matches()) {
                endParagraph(firstLine, paragraph);
                language = source.group(1);
            } else if (line.startsWith("include-code::")) {
                endParagraph(firstLine, paragraph);
                code(i + 1, "java", examples.read(i + 1, line));
            } else if (line.startsWith("include::")) {
                throw new IOException("В снимке нет содержимого " + line + " (" + page + ", строка " + (i + 1) + ")");
            } else if (line.matches("<\\d+>\\s+.*") && !units.isEmpty() && units.getLast().hasCode()) {
                units.getLast().body().append('\n').append(clean(line));
            } else if (
                line.isBlank() || line.startsWith("//") || line.matches("\\[.*]") || line.matches(":[\\w-]+:.*")
                        || line.equals("+")
                        || line.equals("|===")
            ) {
                endParagraph(firstLine, paragraph);
            } else {
                if (paragraph.isEmpty()) {
                    firstLine = i + 1;
                } else {
                    paragraph.append('\n');
                }
                paragraph.append(clean(line));
            }
        }

        endParagraph(firstLine, paragraph);
        endSection();

        return chunks;
    }

    private static String clean(String line) {
        return INLINE.matcher(line).replaceAll(
                m -> java.util.regex.Matcher.quoteReplacement(
                        m.group(2).isEmpty() ? m.group(1) : m.group(2)
                )
        );
    }

    private void endParagraph(int line, StringBuilder paragraph) {
        if (!paragraph.isEmpty()) {
            units.add(new Unit(line, new StringBuilder(paragraph), false));
            paragraph.setLength(0);
        }
    }

    private void code(int line, String language, String body) {
        var unit = units.isEmpty() ? new Unit(line, new StringBuilder(), false) : units.removeLast();
        // Перед короткой вводной фразой часто стоит абзац, объясняющий назначение примера.

        if (!unit.hasCode() && unit.body().length() < 120 && !units.isEmpty() && !units.getLast().hasCode()) {
            var context = units.removeLast();
            context.body().append("\n\n").append(unit.body());
            unit = context;
        }

        if (!unit.body().isEmpty()) {
            unit.body().append("\n\n");
        }
        unit.body().append("```").append(language).append('\n').append(body.stripIndent().stripTrailing())
                .append("\n```");
        units.add(new Unit(unit.line(), unit.body(), true));
    }

    private void endSection() throws IOException {
        if (units.isEmpty()) {
            return;
        }

        if (headings.isEmpty()) {
            throw new IOException("Текст без заголовка раздела в " + page + ", строка " + units.getFirst().line());
        }
        String title = String.join(" / ", headings.values());
        String source = link(headingLine);
        var body = new StringBuilder();
        int first = units.getFirst().line();
        boolean containsCode = false;

        for (Unit unit : units) {
            boolean exceedsTarget = title.length() + body.length() + unit.body().length() + 4 > target;

            if (!body.isEmpty() && (exceedsTarget || containsCode && unit.hasCode())) {
                chunks.add(new Chunk(link(first), title, title + "\n\n" + body, source));
                body.setLength(0);
                first = unit.line();
                containsCode = false;
            }

            if (!body.isEmpty()) {
                body.append("\n\n");
            }
            body.append(unit.body());
            containsCode |= unit.hasCode();
        }

        chunks.add(new Chunk(link(first), title, title + "\n\n" + body, source));
        units.clear();
    }

    private String link(int line) {
        if ("github.com".equalsIgnoreCase(page.getHost()) && page.getPath().contains("/blob/")) {
            return "https://github.com" + page.getRawPath() + "?plain=1#L" + line;
        }

        if ("raw.githubusercontent.com".equalsIgnoreCase(page.getHost())) {
            var parts = page.getRawPath().split("/", 5);

            if (parts.length == 5) {
                return "https://github.com/" + parts[1] + "/" + parts[2] + "/blob/" + parts[3] + "/" + parts[4]
                        + "?plain=1#L" + line;
            }
        }

        return page + "#line=" + (line - 1) + "," + line;
    }

    @FunctionalInterface
    interface Examples {

        String read(int line, String directive) throws IOException;
    }

    /** Строка JSONL для индексирования и цитирования исходного раздела. */
    record Chunk(
            /** Постоянная в пределах снимка ссылка на начало фрагмента. */
            @JsonProperty("_id") String id,
            /** Путь от заголовка документа до текущего раздела. */
            String title,
            /** Индексируемый текст с заголовком и развёрнутыми примерами. */
            String text,
            /** Ссылка на строку заголовка раздела. */
            String source
    ) {}

    private record Unit(
            int line,
            StringBuilder body,
            boolean hasCode
    ) {}
}
