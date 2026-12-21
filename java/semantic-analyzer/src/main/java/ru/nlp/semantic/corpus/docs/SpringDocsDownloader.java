package ru.nlp.semantic.corpus.docs;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import javax.swing.text.MutableAttributeSet;
import javax.swing.text.html.HTML;
import javax.swing.text.html.HTMLEditorKit;
import javax.swing.text.html.parser.ParserDelegator;

import org.springframework.stereotype.Component;
import org.springframework.util.MimeTypeUtils;

import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.io.FileChecksums;

import lombok.RequiredArgsConstructor;

/** Сохраняет исходники документации и связанные Java-примеры в локальном архиве. */
@Component
@RequiredArgsConstructor
public class SpringDocsDownloader {

    private static final int MAX_PAGE_BYTES = 16 * 1024 * 1024;

    private final ObjectMapper json;

    /** Публикует архив только после успешной загрузки всех страниц и записи манифеста. */
    public int download(Path urls, Path output) throws IOException, InterruptedException {
        var sources = readSources(urls);
        Path target = output.toAbsolutePath().normalize();

        if (Files.exists(target) && Files.isSameFile(urls, target)) {
            throw new IOException("Файл ссылок и выходной архив должны различаться.");
        }
        Files.createDirectories(target.getParent());
        Path temporary = Files.createTempFile(target.getParent(), ".spring-docs-", ".part");

        try {
            var pages = new ArrayList<Page>();
            var examples = new LinkedHashMap<URI, Example>();

            try (
                    var http = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL)
                            .connectTimeout(Duration.ofSeconds(15)).build();
                    var zip = new ZipOutputStream(Files.newOutputStream(temporary))
            ) {
                for (var source : sources) {
                    pages.add(downloadPage(http, source, zip, pages.size() + 1, examples));
                }

                writeEntry(
                        zip,
                        "manifest.json",
                        json.writerWithDefaultPrettyPrinter()
                                .writeValueAsBytes(Map.of("pages", pages, "examples", examples.values()))
                );
            }

            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temporary);
        }

        return sources.size();
    }

    private static List<URI> readSources(Path path) throws IOException {
        var sources = new LinkedHashSet<URI>();
        var lines = Files.readAllLines(path, StandardCharsets.UTF_8);

        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i);

            if (i == 0 && line.startsWith("\uFEFF")) {
                line = line.substring(1);
            }
            String address = line.split("#", 2)[0].strip();

            if (address.isEmpty()) {
                continue;
            }

            try {
                var uri = URI.create(address);

                if (
                    uri.getHost() == null
                            || !("http".equalsIgnoreCase(uri.getScheme()) || "https".equalsIgnoreCase(uri.getScheme()))
                ) {
                    throw new IllegalArgumentException();
                }
                sources.add(uri);
            } catch (IllegalArgumentException e) {
                throw new IOException(path + ", строка " + (i + 1) + ": требуется абсолютный HTTP(S) URL.", e);
            }
        }

        if (sources.isEmpty()) {
            throw new IOException("Файл не содержит URL: " + path);
        }

        return List.copyOf(sources);
    }

    private static Page downloadPage(
            HttpClient http,
            URI source,
            ZipOutputStream zip,
            int index,
            Map<URI, Example> examples
    )
            throws IOException, InterruptedException {
        try {
            boolean asciidoc = source.getPath().endsWith(".adoc");
            var response = fetch(http, asciidoc ? SpringAsciiDoc.rawUrl(source) : source);
            String contentType = response.headers().firstValue("Content-Type").orElse("");
            var mime = MimeTypeUtils.parseMimeType(contentType);
            byte[] bytes = response.body();
            String file = "pages/" + index + (asciidoc ? ".adoc" : ".html");
            String version;
            var includes = new LinkedHashMap<Integer, String>();

            if (asciidoc) {
                requireText(response);
                version = SpringAsciiDoc.version(response.uri());

                for (var ref : SpringAsciiDoc.examples(response.uri(), new String(bytes, StandardCharsets.UTF_8))) {
                    Example example = examples.get(ref.url());

                    if (example == null) {
                        var java = fetch(http, ref.url());
                        requireText(java);
                        String name = ref.url().getPath().substring(ref.url().getPath().lastIndexOf('/') + 1);
                        String entry = "examples/" + (examples.size() + 1) + "/" + name;
                        writeEntry(zip, entry, java.body());
                        example = new Example(java.uri(), entry, FileChecksums.hash(java.body()));
                        examples.put(ref.url(), example);
                    }
                    includes.put(ref.line(), example.file());
                }
            } else {
                String type = mime.getType() + "/" + mime.getSubtype();

                if (!("text/html".equalsIgnoreCase(type) || "application/xhtml+xml".equalsIgnoreCase(type))) {
                    throw new IOException("Ожидался HTML, получен " + contentType);
                }
                var charset = Objects.requireNonNullElse(mime.getCharset(), StandardCharsets.UTF_8);
                version = readVersion(bytes, charset);
            }
            writeEntry(zip, file, bytes);

            return new Page(source, response.uri(), file, version, contentType, FileChecksums.hash(bytes), includes);
        } catch (IOException | IllegalArgumentException e) {
            throw new IOException(source + " — " + e.getMessage(), e);
        }
    }

    private static HttpResponse<byte[]> fetch(HttpClient http, URI uri) throws IOException, InterruptedException {
        var request = HttpRequest.newBuilder(uri).timeout(Duration.ofSeconds(60)).GET().build();
        var response = http.send(
                request,
                HttpResponse.BodyHandlers.limiting(HttpResponse.BodyHandlers.ofByteArray(), MAX_PAGE_BYTES)
        );

        if (response.statusCode() != 200) {
            throw new IOException("HTTP " + response.statusCode() + " " + uri);
        }

        if (response.body().length == 0) {
            throw new IOException("Пустой файл " + uri);
        }

        return response;
    }

    private static void requireText(HttpResponse<byte[]> response) throws IOException {
        var type = response.headers().firstValue("Content-Type").orElse("");

        if (!MimeTypeUtils.TEXT_PLAIN.includes(MimeTypeUtils.parseMimeType(type))) {
            throw new IOException(
                    "Ожидался исходный текст (text/plain), получен " + type + " по адресу " + response.uri()
            );
        }
    }

    private static String readVersion(byte[] bytes, Charset charset) throws IOException {
        class VersionTag extends HTMLEditorKit.ParserCallback {

            private String value;

            @Override
            public void handleSimpleTag(HTML.Tag tag, MutableAttributeSet attributes, int position) {
                if (
                    tag == HTML.Tag.META
                            && "version".equalsIgnoreCase((String) attributes.getAttribute(HTML.Attribute.NAME))
                ) {
                    value = (String) attributes.getAttribute(HTML.Attribute.CONTENT);
                }
            }
        }
        var version = new VersionTag();

        try (var reader = new InputStreamReader(new ByteArrayInputStream(bytes), charset)) {
            new ParserDelegator().parse(reader, version, true);
        }

        return version.value;
    }

    private static void writeEntry(ZipOutputStream zip, String file, byte[] bytes) throws IOException {
        var entry = new ZipEntry(file);
        entry.setTime(0);
        zip.putNextEntry(entry);
        zip.write(bytes);
        zip.closeEntry();
    }

    /** Запись manifest.json для одного локального документа. */
    private record Page(
            /** URL страницы из списка. */
            URI url,
            /** Адрес ответа после перенаправлений, база для относительных ссылок. */
            URI resolvedUrl,
            /** Имя страницы внутри архива. */
            String file,
            /** Версия из тега релиза GitHub или метатега HTML. */
            String version,
            /** Заголовок Content-Type исходного ответа. */
            String contentType,
            /** SHA-256 сохранённого файла. */
            String sha256,
            /** Номер строки include-code (с единицы) и путь к локальному Java-файлу. */
            Map<Integer, String> includes
    ) {}

    /** Исходный адрес и контрольная сумма примера по его пути в архиве. */
    private record Example(
            URI url,
            String file,
            String sha256
    ) {}
}
