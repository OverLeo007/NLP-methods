package ru.nlp.semantic.corpus.docs;

import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.List;
import java.util.TreeMap;
import java.util.regex.Pattern;

import lombok.AccessLevel;
import lombok.NoArgsConstructor;

/** Определяет пути к Java-примерам по соглашениям Antora для Spring Framework и Boot. */
@NoArgsConstructor(access = AccessLevel.PRIVATE)
final class SpringAsciiDoc {

    private static final String FRAMEWORK_PAGES = "/framework-docs/modules/ROOT/pages/";

    private static final String BOOT_PAGES = "/src/docs/antora/modules/reference/pages/";

    private static final Pattern BLOB = Pattern.compile("^/([^/]+)/([^/]+)/blob/(.+)$");

    private static final Pattern ANCHOR = Pattern.compile("\\[\\[([\\w.-]+)]]");

    static final Pattern HEADING = Pattern.compile("(=+)\\s+(.+)");

    static final Pattern FENCE = Pattern.compile("-{4,}|\\.{4,}|/{4,}");

    private static final Pattern INCLUDE = Pattern.compile("include-code::(\\./)?([\\w-]+(?:/[\\w-]+)*)\\[.*]");

    static URI rawUrl(URI source) {
        var blob = BLOB.matcher(source.getRawPath());

        if ("github.com".equalsIgnoreCase(source.getHost()) && blob.matches()) {
            return URI.create(
                    "https://raw.githubusercontent.com/" + blob.group(1) + "/" + blob.group(2) + "/" + blob.group(3)
            );
        }

        return source;
    }

    static String version(URI raw) {
        String[] parts = raw.getPath().split("/", 5);

        if (
            "raw.githubusercontent.com".equalsIgnoreCase(raw.getHost()) && parts.length == 5
                    && parts[3].matches("v[0-9]+(?:\\.[0-9]+){2}")
        ) {
            return parts[3].substring(1);
        }

        return null;
    }

    static List<ExampleRef> examples(URI page, String source) throws IOException {
        var result = new ArrayList<ExampleRef>();
        var sections = new TreeMap<Integer, String>();
        String pendingId = null;
        String delimiter = null;
        int number = 0;

        for (var line : source.lines().toList()) {
            number++;

            if (delimiter != null) {
                if (line.equals(delimiter)) {
                    delimiter = null;
                }
                continue;
            }

            if (FENCE.matcher(line).matches()) {
                delimiter = line;
                continue;
            }
            var anchor = ANCHOR.matcher(line);
            var heading = HEADING.matcher(line);

            if (anchor.matches()) {
                pendingId = anchor.group(1);
            } else if (heading.matches()) {
                int level = heading.group(1).length();
                sections.tailMap(level).clear();

                if (pendingId != null) {
                    sections.put(level, pendingId);
                }
                pendingId = null;
            } else if (line.startsWith("include-code::")) {
                var include = INCLUDE.matcher(line);

                if (!include.matches() || sections.isEmpty()) {
                    throw new IOException("Не удалось определить Java-пример в строке " + number + " файла " + page);
                }
                var section = sections.lastEntry().getValue().replace("-", "").replace('.', '/');
                result.add(
                        new ExampleRef(number, exampleUrl(page, section, include.group(1) != null, include.group(2)))
                );
            } else if (!line.startsWith("[") && !line.isBlank()) {
                pendingId = null;
            }
        }

        return result;
    }

    private static URI exampleUrl(URI page, String section, boolean relative, String name) throws IOException {
        String path = page.getRawPath();
        boolean framework = path.contains(FRAMEWORK_PAGES);
        String marker = framework ? FRAMEWORK_PAGES : BOOT_PAGES;
        int start = path.indexOf(marker);

        if (start < 0) {
            throw new IOException("Неизвестен каталог Java-примеров для " + page);
        }
        String root = framework
                ? "/framework-docs/src/main/java/org/springframework/docs/"
                : "/src/main/java/org/springframework/boot/docs/";
        String pagePath = path.substring(start + marker.length());
        String directory = relative ? pagePath.substring(0, pagePath.lastIndexOf('/') + 1) : "";

        return page.resolve(path.substring(0, start) + root + directory + section + "/" + name + ".java");
    }

    record ExampleRef(
            int line,
            URI url
    ) {}
}
