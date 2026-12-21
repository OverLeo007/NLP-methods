package ru.nlp.semantic.corpus.docs;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIOException;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.ZipFile;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;

import ru.nlp.semantic.PrepareCommand;
import ru.nlp.semantic.io.FileChecksums;

import picocli.CommandLine;

class SpringDocsDownloaderTest {

    private static final byte[] HTML = """
            <!doctype html><html><head><meta content="6.2.19" name="version"></head>
            <body><h2 id="api">Клиент</h2><pre>Flux&lt;Quote&gt; quotes;</pre></body></html>
            """.getBytes(StandardCharsets.UTF_8);

    @TempDir
    private Path directory;

    private final ObjectMapper json = new ObjectMapper();

    private final SpringDocsDownloader downloader = new SpringDocsDownloader(json);

    private final AtomicInteger requests = new AtomicInteger();

    private HttpServer server;

    private String base;

    private Path urls;

    private Path archive;

    @BeforeEach
    void start() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/page", exchange -> {
            try (exchange) {
                requests.incrementAndGet();
                exchange.getResponseHeaders().set("Content-Type", "text/html; charset=UTF-8");
                exchange.sendResponseHeaders(200, HTML.length);
                exchange.getResponseBody().write(HTML);
            }
        });
        server.createContext("/moved", exchange -> {
            try (exchange) {
                exchange.getResponseHeaders().set("Location", "/page");
                exchange.sendResponseHeaders(302, -1);
            }
        });
        server.createContext("/binary", exchange -> {
            try (exchange) {
                exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                exchange.sendResponseHeaders(200, HTML.length);
                exchange.getResponseBody().write(HTML);
            }
        });
        server.start();
        base = "http://127.0.0.1:" + server.getAddress().getPort();
        urls = directory.resolve("urls.txt");
        archive = directory.resolve("docs.zip");
    }

    @AfterEach
    void stop() {
        server.stop(0);
    }

    @Test
    void capturesOriginalBytesAndSourceAfterRedirectAndReplacesSnapshot() throws Exception {
        Files.writeString(urls, "\uFEFF# список\n" + base + "/moved#section\n\n" + base + "/moved\n" + base + "/page");
        assertThat(downloader.download(urls, archive)).isEqualTo(2);
        assertThat(requests.get()).isEqualTo(2);

        try (var zip = new ZipFile(archive.toFile())) {
            var pages = json.readTree(zip.getInputStream(zip.getEntry("manifest.json"))).get("pages");
            assertThat(pages.size()).isEqualTo(2);
            var page = pages.get(0);
            assertThat(page.get("url").asText()).isEqualTo(base + "/moved");
            assertThat(page.get("resolvedUrl").asText()).isEqualTo(base + "/page");
            assertThat(page.get("version").asText()).isEqualTo("6.2.19");
            assertThat(page.get("sha256").asText()).isEqualTo(FileChecksums.hash(HTML));
            assertThat(zip.getInputStream(zip.getEntry(page.get("file").asText())).readAllBytes())
                    .containsExactly(HTML);
        }

        Files.writeString(urls, base + "/page");
        assertThat(downloader.download(urls, archive)).isOne();

        try (var zip = new ZipFile(archive.toFile())) {
            assertThat(zip.size()).isEqualTo(2);
        }
    }

    @Test
    void storesOriginalAsciiDocAndResolvesExamplesBySection() throws Exception {
        String root = "/org/repo/v3.5.16/docs/";
        String source = root + "src/docs/antora/modules/reference/pages/io/client.adoc";
        String javaRoot = root + "src/main/java/org/springframework/boot/docs/io/";
        String text = """
                = HTTP
                [[io.first-client]]
                == First
                include-code::MyService[tag=init]
                include-code::MyService[tag=call]
                [[io.second-client]]
                == Second
                include-code::MyService[]
                ----
                include-code::LiteralExample[]
                ----
                """;
        addText(source, text);
        addText(javaRoot + "firstclient/MyService.java", "class First {}");
        addText(javaRoot + "secondclient/MyService.java", "class Second {}");
        Files.writeString(urls, base + source);
        assertThat(downloader.download(urls, archive)).isOne();
        assertThat(requests.get()).isEqualTo(3);

        try (var zip = new ZipFile(archive.toFile())) {
            var manifest = json.readTree(zip.getInputStream(zip.getEntry("manifest.json")));
            var page = manifest.at("/pages/0");
            assertThat(page.get("file").asText()).endsWith(".adoc");
            assertThat(zip.getInputStream(zip.getEntry(page.get("file").asText())).readAllBytes())
                    .containsExactly(text.getBytes(StandardCharsets.UTF_8));
            assertThat(manifest.get("examples").size()).isEqualTo(2);
            var includes = page.get("includes");
            assertThat(includes.get("4")).isEqualTo(includes.get("5"));
            assertThat(includes.get("8")).isNotEqualTo(includes.get("4"));
            assertThat(includes.size()).isEqualTo(3);
            assertThat(
                    new String(
                            zip.getInputStream(zip.getEntry(includes.get("8").asText())).readAllBytes(),
                            StandardCharsets.UTF_8
                    )
            )
                    .isEqualTo("class Second {}");
        }

        String before = FileChecksums.hash(archive);
        server.removeContext(javaRoot + "firstclient/MyService.java");
        assertThatIOException().isThrownBy(() -> downloader.download(urls, archive))
                .withMessageContaining("MyService.java");
        assertThat(FileChecksums.hash(archive)).isEqualTo(before);
    }

    private void addText(String path, String text) {
        server.createContext(path, exchange -> {
            try (exchange) {
                requests.incrementAndGet();
                byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
                exchange.getResponseHeaders().set("Content-Type", "text/plain; charset=UTF-8");
                exchange.sendResponseHeaders(200, bytes.length);
                exchange.getResponseBody().write(bytes);
            }
        });
    }

    @Test
    void prepareBuildsTheSameJsonlFromUrlsAndAnOfflineSnapshot() throws IOException, InterruptedException {
        String path = "/guide.adoc";
        addText(path, "= Guide\n\nCall the client.\n\n[source,java]\n----\nclient.get();\n----\n");
        Files.writeString(urls, base + path);
        Path output = directory.resolve("result.jsonl");
        var cli = new CommandLine(new PrepareCommand(downloader, new SpringChunkCorpus(json)));
        assertThat(cli.execute("--urls", urls.toString(), "--output", output.toString())).isZero();
        String corpus = Files.readString(output);
        var row = json.readTree(corpus);
        assertThat(row.path("text").asText()).contains("Call the client.", "client.get();");
        assertThat(row.path("source").asText()).startsWith(base + path);

        downloader.download(urls, archive);
        server.removeContext(path);
        Path offline = directory.resolve("offline.jsonl");
        assertThat(cli.execute("--input", archive.toString(), "--output", offline.toString())).isZero();
        assertThat(Files.readString(offline)).isEqualTo(corpus);
        assertThat(requests.get()).isEqualTo(2);

        cli.setExecutionExceptionHandler((_, _, _) -> 1);
        assertThat(cli.execute("--input", urls.toString(), "--output", output.toString())).isNotZero();
        assertThat(Files.readString(output)).isEqualTo(corpus);
    }

    @Test
    void preservesPreviousSnapshotOnHttpOrContentError() throws Exception {
        Files.writeString(urls, base + "/page");
        downloader.download(urls, archive);
        byte[] before = Files.readAllBytes(archive);

        for (String badPath : new String[]{"/missing", "/binary"}) {
            Files.writeString(urls, base + "/page\n" + base + badPath);
            assertThatIOException().isThrownBy(() -> downloader.download(urls, archive)).withMessageContaining(badPath);
            assertThat(Files.readAllBytes(archive)).containsExactly(before);
            assertThat(directory).isDirectoryNotContaining("glob:*.part");
        }
    }

    @Test
    void identifiesInvalidLineBeforeDownloadingAnyPage() throws IOException {
        Files.writeString(urls, base + "/page\nfile:///tmp/page");
        assertThatIOException().isThrownBy(() -> downloader.download(urls, archive)).withMessageContaining("строка 2");
        assertThat(requests.get()).isZero();
        assertThat(archive).doesNotExist();
    }
}
