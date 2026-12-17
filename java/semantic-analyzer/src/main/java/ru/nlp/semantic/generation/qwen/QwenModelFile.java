package ru.nlp.semantic.generation.qwen;

import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.URI;
import java.nio.channels.FileChannel;
import java.nio.channels.OverlappingFileLockException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.function.Consumer;

import ru.nlp.semantic.io.FileChecksums;

import lombok.AccessLevel;
import lombok.RequiredArgsConstructor;

/** Проверка и потоковая загрузка файла весов локальной языковой модели. */
@RequiredArgsConstructor(access = AccessLevel.PACKAGE)
public final class QwenModelFile {

    private static final String NAME = "qwen2.5-3b-instruct-q4_k_m.gguf";

    /** Официальный файл Qwen2.5-3B-Instruct Q4_K_M из фиксированной ревизии Hugging Face. */
    public static final QwenModelFile QWEN_3B = new QwenModelFile(
            URI.create(
                    "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/"
                            + "cc1e68eea5f05f88f41a6de1fc73110178f23715/" + NAME
            ),
            2_104_932_768L,
            "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
    );

    private final URI source;

    private final long size;

    private final String sha256;

    /** Проверяет подготовленный GGUF для автономного диалога. */
    public Path requireLocal(Path directory) throws IOException {
        Path target = directory.toAbsolutePath().normalize().resolve(NAME);

        if (Files.notExists(target)) {
            throw new IOException(
                    "Файл " + target + " отсутствует. Выполните prepare-qwen --dir \"" + directory + "\"."
            );
        }
        verify(target, _ -> {
        });

        return target;
    }

    /** Возвращает проверенный локальный файл. Обращается к сети только при отсутствии файла. */
    public Path prepare(Path directory, Consumer<String> progress) throws IOException {
        Path target = directory.toAbsolutePath().normalize().resolve(NAME);

        if (Files.exists(target)) {
            verify(target, progress);

            return target;
        }
        Files.createDirectories(target.getParent());
        Path lockFile = target.resolveSibling(NAME + ".lock");

        try (
                var channel = FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
                var lock = channel.tryLock()
        ) {
            if (lock == null) {
                throw new IOException("Загрузка уже выполняется в " + directory);
            }

            if (Files.exists(target)) {
                verify(target, progress);

                return target;
            }

            Path partial = target.resolveSibling(NAME + ".part");

            try {
                download(partial, progress);
                verify(partial, progress);
                Files.move(partial, target, StandardCopyOption.ATOMIC_MOVE);
            } finally {
                Files.deleteIfExists(partial);
            }
        } catch (OverlappingFileLockException exception) {
            throw new IOException("Загрузка уже выполняется в " + directory, exception);
        }

        return target;
    }

    private void download(Path partial, Consumer<String> progress) throws IOException {
        var connection = (HttpURLConnection) source.toURL().openConnection();
        connection.setInstanceFollowRedirects(true);
        connection.setConnectTimeout(30_000);
        connection.setReadTimeout(60_000);
        progress.accept("Загрузка " + NAME + " (" + size + " байт)");

        try {
            int status = connection.getResponseCode();

            if (status != HttpURLConnection.HTTP_OK) {
                throw new IOException("Сервер модели вернул HTTP " + status);
            }

            try (var input = connection.getInputStream(); var output = Files.newOutputStream(partial)) {
                byte[] buffer = new byte[65536];
                long received = 0;
                int nextPercent = 10;
                int count;

                while ((count = input.read(buffer)) != -1) {
                    received += count;

                    if (received > size) {
                        throw new IOException("Ответ сервера превышает размер модели " + size + " байт");
                    }
                    output.write(buffer, 0, count);
                    int percent = (int) (received * 100 / size);

                    if (percent >= nextPercent) {
                        progress.accept("Получено " + percent + "%");
                        nextPercent = (percent / 10 + 1) * 10;
                    }
                }
            }
        } finally {
            connection.disconnect();
        }
    }

    private void verify(Path file, Consumer<String> progress) throws IOException {
        if (!Files.isRegularFile(file) || Files.size(file) != size) {
            throw new IOException("Ожидается файл размером " + size + " байт: " + file);
        }
        progress.accept("Проверка SHA-256: " + file);

        if (!sha256.equals(FileChecksums.hash(file))) {
            throw new IOException("Не совпадает SHA-256 файла " + file);
        }
    }
}
