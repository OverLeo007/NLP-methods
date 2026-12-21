package ru.nlp.semantic.generation.qwen;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIOException;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import com.sun.net.httpserver.HttpServer;

class QwenModelFileTest {

    private static final String CONTENT = "abc";

    private static final String SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    @TempDir
    private Path directory;

    private final AtomicInteger requests = new AtomicInteger();

    private HttpServer server;

    private QwenModelFile model;

    private volatile String body = CONTENT;

    private volatile int status = 200;

    @BeforeEach
    void startServer() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/resolve", exchange -> {
            requests.incrementAndGet();
            exchange.getResponseHeaders().set("Location", "/weights");
            exchange.sendResponseHeaders(302, -1);
            exchange.close();
        });
        server.createContext("/weights", exchange -> {
            try (exchange) {
                byte[] bytes = body.getBytes(StandardCharsets.US_ASCII);
                exchange.sendResponseHeaders(status, bytes.length);
                exchange.getResponseBody().write(bytes);
            }
        });
        server.start();
        var source = URI.create("http://127.0.0.1:" + server.getAddress().getPort() + "/resolve");
        model = new QwenModelFile(source, CONTENT.length(), SHA256);
    }

    @AfterEach
    void stopServer() {
        server.stop(0);
    }

    @Test
    void followsRedirectThenVerifiesCacheWithoutFurtherRequests() throws IOException {
        Path file = model.prepare(directory, _ -> {
        });
        assertThat(file).hasContent(CONTENT);
        assertThat(model.prepare(directory, _ -> {
        })).isEqualTo(file);

        Files.writeString(file, "bad");
        assertThatIOException().isThrownBy(() -> model.prepare(directory, _ -> {
        })).withMessageContaining("SHA-256");
        assertThat(requests.get()).isOne();
    }

    @ParameterizedTest
    @ValueSource(strings = {"a", "bad", "abcd"})
    void rejectsInvalidResponseAndCanRetry(String response) throws IOException {
        body = response;
        assertThatIOException().isThrownBy(() -> model.prepare(directory, _ -> {
        }));
        assertThat(directory).isDirectoryNotContaining("glob:*.gguf").isDirectoryNotContaining("glob:*.part");

        body = CONTENT;
        assertThat(model.prepare(directory, _ -> {
        })).hasContent(CONTENT);
        assertThat(requests.get()).isEqualTo(2);
    }

    @Test
    void chatRequiresPreparedWeightsWithoutDownloading() throws IOException {
        assertThatIOException().isThrownBy(() -> model.requireLocal(directory)).withMessageContaining("prepare-qwen");
        assertThat(requests.get()).isZero();
        Path file = model.prepare(directory, _ -> {
        });
        assertThat(model.requireLocal(directory)).isEqualTo(file);
        Files.writeString(file, "bad");
        assertThatIOException().isThrownBy(() -> model.requireLocal(directory)).withMessageContaining("SHA-256");
        assertThat(requests.get()).isOne();
    }

    @Test
    void reportsHttpFailureWithoutCreatingModel() {
        status = 503;
        assertThatIOException().isThrownBy(() -> model.prepare(directory, _ -> {
        })).withMessageContaining("503");
        assertThat(directory).isDirectoryNotContaining("glob:*.gguf").isDirectoryNotContaining("glob:*.part");
    }
}
