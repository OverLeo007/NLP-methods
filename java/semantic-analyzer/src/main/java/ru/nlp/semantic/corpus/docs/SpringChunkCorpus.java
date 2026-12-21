package ru.nlp.semantic.corpus.docs;

import java.io.IOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.HashMap;
import java.util.HashSet;
import java.util.regex.Pattern;
import java.util.zip.ZipFile;

import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.io.FileChecksums;

import lombok.RequiredArgsConstructor;

/** Преобразует локальный снимок AsciiDoc в поисковый корпус JSONL. */
@Component
@RequiredArgsConstructor
public class SpringChunkCorpus {

    private static final Pattern TAG = Pattern.compile("[,\\[]\\s*tag=([^,\\]]+)");

    private static final Pattern MARKER = Pattern.compile("\\s*//\\s*(tag|end)::([^\\[]+)\\[\\s*]\\s*");

    private final ObjectMapper json;

    /** Сохраняет корпус атомарно и возвращает число различных поисковых документов. */
    public int prepare(Path input, Path output, int target) throws IOException {
        if (target <= 0) {
            throw new IOException("--max-chars должен быть положительным.");
        }
        Path destination = output.toAbsolutePath().normalize();

        if (Files.exists(destination) && Files.isSameFile(input, destination)) {
            throw new IOException("Архив и выходной JSONL должны различаться.");
        }
        Files.createDirectories(destination.getParent());
        Path temporary = Files.createTempFile(destination.getParent(), ".chunks-", ".part");
        var ids = new HashSet<String>();

        try {
            try (var zip = new ZipFile(input.toFile()); var writer = Files.newBufferedWriter(temporary)) {
                var manifest = json.readTree(bytes(zip, "manifest.json"));

                if (manifest == null || !manifest.path("pages").isArray()) {
                    throw new IOException("В манифесте отсутствует список страниц.");
                }
                var examples = new HashMap<String, JsonNode>();

                for (var example : manifest.path("examples")) {
                    examples.put(example.path("file").asText(), example);
                }

                for (var page : manifest.path("pages")) {
                    String file = page.path("file").asText();

                    if (!file.endsWith(".adoc")) {
                        throw new IOException("Ожидается страница AsciiDoc, получен " + file);
                    }
                    var url = URI.create(page.path("url").asText());

                    if (url.getHost() == null || url.getFragment() != null) {
                        throw new IOException("Неверный URL страницы " + file + ": " + url);
                    }
                    var lines = checkedText(zip, page).lines().toList();
                    var parser = new AsciiDocChunks(url, target);
                    var chunks = parser.parse(lines, (line, directive) -> {
                        String name = page.path("includes").path(String.valueOf(line)).asText();
                        var example = examples.get(name);

                        if (example == null) {
                            throw new IOException("Отсутствует пример для " + file + ", строка " + line);
                        }

                        return snippet(checkedText(zip, example), directive, name);
                    });

                    for (var chunk : chunks) {
                        if (!ids.add(chunk.id())) {
                            throw new IOException("Повторяющийся ID фрагмента: " + chunk.id());
                        }
                        writer.write(json.writeValueAsString(chunk));
                        writer.write('\n');
                    }
                }
            }

            if (ids.isEmpty()) {
                throw new IOException("Архив не содержит текста для поиска.");
            }
            Files.move(temporary, destination, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temporary);
        }

        return ids.size();
    }

    private static byte[] bytes(ZipFile zip, String file) throws IOException {
        var entry = zip.getEntry(file);

        if (entry == null || entry.isDirectory()) {
            throw new IOException("В архиве отсутствует " + file);
        }

        try (var in = zip.getInputStream(entry)) {
            if (entry.getSize() > 16 * 1024 * 1024) {
                throw new IOException("Файл превышает 16 МиБ: " + file);
            }

            return in.readAllBytes();
        }
    }

    private static String checkedText(ZipFile zip, JsonNode item) throws IOException {
        String file = item.path("file").asText();
        var bytes = bytes(zip, file);

        if (!FileChecksums.hash(bytes).equals(item.path("sha256").asText())) {
            throw new IOException("Не совпадает SHA-256 файла " + file);
        }

        return new String(bytes, StandardCharsets.UTF_8);
    }

    private static String snippet(String java, String directive, String file) throws IOException {
        var attribute = TAG.matcher(directive);
        String tag = attribute.find() ? attribute.group(1).strip() : null;

        if (tag == null) {
            if (
                java.startsWith("/*") && java.indexOf("*/") > 0
                        && java.substring(0, java.indexOf("*/")).contains("Copyright")
            ) {
                java = java.substring(java.indexOf("*/") + 2).stripLeading();
            }
        }
        boolean active = tag == null;
        var code = new StringBuilder();

        for (var line : java.lines().toList()) {
            var marker = MARKER.matcher(line);

            if (marker.matches()) {
                if (marker.group(2).equals(tag)) {
                    active = marker.group(1).equals("tag");
                }
            } else if (active) {
                code.append(line).append('\n');
            }
        }

        if (code.isEmpty() || (tag != null && active)) {
            throw new IOException("Пустой или незакрытый фрагмент " + tag + " в файле " + file);
        }

        return code.toString().stripTrailing();
    }
}
