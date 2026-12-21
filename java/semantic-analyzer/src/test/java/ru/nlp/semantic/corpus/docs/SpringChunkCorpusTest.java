package ru.nlp.semantic.corpus.docs;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIOException;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.corpus.dto.Document;
import ru.nlp.semantic.corpus.reader.JsonlCorpusReader;
import ru.nlp.semantic.io.FileChecksums;

class SpringChunkCorpusTest {

    private static final String URL = "https://github.com/example/repo/blob/v1/reference/new.adoc";

    private static final String PAGE = """
            = New API
            [[some-anchor]]
            == A first section
            A paragraph that can be searched on its own.

            A second independent paragraph.

            Read the next event as follows.

            [tabs]
            ======
            Java::
            +
            [source,java]
            ----
              client.nextEvent();

              // == Not a heading
            ----
            Kotlin::
            +
            [source,kotlin]
            ----
            omitKotlin()
            ----
            ======
            === A nested section without an anchor
            Set the mode in the builder.

            include-code::Shared[tag=setup,indent=0]

            A final unrelated paragraph.
            """;

    private static final String EXAMPLE = """
            class Shared {
                // tag::setup[]
                void configure() {}
                // end::setup[]
                void unrelated() {}
            }
            """;

    @TempDir
    private Path directory;

    private final ObjectMapper json = new ObjectMapper();

    private final SpringChunkCorpus corpus = new SpringChunkCorpus(json);

    @Test
    void keepsCodeAndExplanationAtTinyLimitAndLinksToTheActualHeading() throws IOException {
        Path archive = snapshot(PAGE);
        Path out = directory.resolve("chunks.jsonl");
        int count = corpus.prepare(archive, out, 18);
        List<JsonNode> rows = new ArrayList<>();

        for (var line : Files.readAllLines(out)) {
            rows.add(json.readTree(line));
        }

        assertThat(count).isEqualTo(rows.size()).isGreaterThan(2);
        assertThat(rows).extracting(row -> row.get("_id").asText()).doesNotHaveDuplicates();
        var inline = containing(rows, "client.nextEvent()");
        assertThat(inline.get("text").asText()).contains("Read the next event as follows.")
                .doesNotContain("omitKotlin()");
        assertThat(inline.get("source").asText()).isEqualTo(URL + "?plain=1#L3");
        var tagged = containing(rows, "void configure()");
        assertThat(tagged.get("text").asText()).contains("Set the mode in the builder.").doesNotContain("unrelated()");
        assertThat(tagged.get("title").asText())
                .isEqualTo("New API / A first section / A nested section without an anchor");
        assertThat(tagged.get("source").asText()).isEqualTo(URL + "?plain=1#L27");
        var stored = Files.readString(out);
        corpus.prepare(archive, out, 18);
        assertThat(Files.readString(out)).isEqualTo(stored);
        var docs = new ArrayList<Document>();
        new JsonlCorpusReader(json).scan(out, docs::add);
        assertThat(docs).hasSize(count);
    }

    @Test
    void incompleteExampleKeepsExistingCorpus() throws IOException {
        Path archive = snapshot(PAGE.replace("tag=setup", "tag=missing"));
        var out = directory.resolve("chunks.jsonl");
        Files.writeString(out, "previous corpus");
        assertThatIOException().isThrownBy(() -> corpus.prepare(archive, out, 100)).withMessageContaining("missing");
        assertThat(Files.readString(out)).isEqualTo("previous corpus");
        assertThat(directory).isDirectoryNotContaining("glob:*.part");
    }

    private JsonNode containing(List<JsonNode> rows, String text) {
        return rows.stream().filter(row -> row.get("text").asText().contains(text)).findFirst().orElseThrow();
    }

    private Path snapshot(String page) throws IOException {
        Path archive = directory.resolve("spring.zip");
        String exampleFile = "examples/1/Shared.java";
        long at = page.lines().takeWhile(line -> !line.startsWith("include-code::")).count() + 1;
        var entry = Map.of(
                "file",
                "pages/1.adoc",
                "sha256",
                hash(page),
                "url",
                URL,
                "includes",
                Map.of(Long.toString(at), exampleFile)
        );
        var manifest = Map
                .of("pages", List.of(entry), "examples", List.of(Map.of("file", exampleFile, "sha256", hash(EXAMPLE))));

        try (var zip = new ZipOutputStream(Files.newOutputStream(archive))) {
            for (var file : Map
                    .of("manifest.json", json.writeValueAsString(manifest), "pages/1.adoc", page, exampleFile, EXAMPLE)
                    .entrySet()) {
                zip.putNextEntry(new ZipEntry(file.getKey()));
                zip.write(file.getValue().getBytes(StandardCharsets.UTF_8));
                zip.closeEntry();
            }
        }

        return archive;
    }

    private static String hash(String text) {
        return FileChecksums.hash(text.getBytes(StandardCharsets.UTF_8));
    }
}
